#!/usr/bin/env python3
"""Resident-only OpenAI edit-prediction benchmark (Python standard library).

Default: network-free plan, human-readable stdout. Example:
  python3 tests/benchmark_edits.py --model exact:name --context 4096 \
      --prompt-file base.fim --next-prompt-file edited.fim
Add --run to contact the server; --json selects JSON stdout. --output writes an
exclusively created JSON report, independently of stdout format. Exit codes:
0 = plan/matching run, 1 = target mismatch, 2 = invalid input/aborted run.

Files are decoded as strict UTF-8 without newline conversion, stripping, FIM
wrapping, or template insertion. Omit --next-prompt-file for an identical target.
The raw text is sent to /v1/completions, not chat. No prompt or generated text,
file paths, server metadata, or authentication values are included in reports.

--timeout is a per-request elapsed budget checked between bounded reads, also
used as urllib's socket inactivity timeout. It is NOT a hard socket deadline:
a blocking socket operation or DNS lookup can overrun the elapsed budget. In
particular, this does not provide a hard real-time cancellation guarantee.
"""

import argparse
import hashlib
import ipaddress
import json
import math
import os
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

MAX_PROMPT_BYTES = 1024 * 1024
MAX_REQUEST_BYTES = 1024 * 1024
MAX_METADATA_BYTES = 1024 * 1024
MAX_LINE_BYTES = 256 * 1024
MAX_STREAM_BYTES = 8 * 1024 * 1024
READ_BYTES = 16 * 1024
NOTES = [
    "Cancellation means client disconnect after the first nonempty text delta; "
    "native cancellation is not proven and generation may already have finished.",
    "Each condition primes with the base prompt before measuring the same target. "
    "Priming timings are recorded but excluded from all target summaries.",
    "This is a cache-warm, repeated workload, not a cold-cache or isolated-cache test. "
    "No caches are flushed; earlier requests can affect later conditions.",
    "Condition order alternates by repetition. No sleeps, retries, or requests "
    "intervene between a base disconnect and its target request.",
    "TTFT is observed first nonempty text, including transport time, not a lifecycle "
    "event or server-side prefill measurement. Token counts are server-reported usage.",
    "Timeout checks occur between bounded reads; urllib's socket timeout is an "
    "inactivity timeout, not a hard wall-clock deadline. DNS or a blocking socket "
    "operation can overrun the elapsed budget.",
    "Resident model/context preflight is a snapshot, not a residency lease. "
    "No load permission, context override, keep_alive, or model-management calls are sent.",
    "A speedup ratio is descriptive only and is suppressed if any paired target "
    "hash, usage token count, or finish reason differs; no native-cache win is inferred.",
]


class BenchmarkError(Exception):
    """A safe-to-display error containing no request/response text or secrets."""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def strict_json(data):
    def reject_constant(value):
        raise ValueError("Nonfinite JSON number")

    try:
        return json.loads(data, parse_constant=reject_constant)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise BenchmarkError("Invalid JSON received from server") from error


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise BenchmarkError("HTTP redirects are disabled")


def base_url(value, allow_remote=False):
    try:
        parsed = urllib.parse.urlsplit(value)
        port = parsed.port
        valid = (
            parsed.scheme in ("http", "https")
            and parsed.hostname
            and parsed.username is None
            and parsed.password is None
            and not parsed.query
            and not parsed.fragment
            and parsed.path in ("", "/")
            and (port is None or port > 0)
            and not any(ord(char) <= 32 or ord(char) == 127 for char in value)
        )
    except ValueError as error:
        raise BenchmarkError("Invalid base URL") from error
    if not valid:
        raise BenchmarkError(
            "Use an HTTP(S) origin without credentials, path, query, or fragment"
        )
    local = parsed.hostname.lower() == "localhost"
    try:
        local = local or ipaddress.ip_address(parsed.hostname).is_loopback
    except ValueError:
        pass
    if not local and not allow_remote:
        raise BenchmarkError(
            "Non-loopback server requires --allow-remote; it receives prompts and authentication"
        )
    return value.rstrip("/")


def read_prompt(path):
    try:
        with path.open("rb") as source:
            data = source.read(MAX_PROMPT_BYTES + 1)
    except OSError as error:
        raise BenchmarkError("Cannot read a prompt file") from error
    if not data or len(data) > MAX_PROMPT_BYTES:
        raise BenchmarkError("Prompt files must contain 1..1048576 bytes")
    try:
        text = data.decode("utf-8")
    except UnicodeError as error:
        raise BenchmarkError("Prompt files must be valid UTF-8") from error
    return text, {"sha256": digest(data), "bytes": len(data)}


def request_payload(model, text, max_tokens):
    return {
        "model": model,
        "prompt": text,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def encode_payload(payload):
    # ensure_ascii=False preserves UTF-8 code points; JSON escaping is lossless.
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(data) > MAX_REQUEST_BYTES:
        raise BenchmarkError("Encoded completion request exceeds the 1 MiB body limit")
    return data


def check_time(started, clock, timeout):
    now = clock()
    if now - started > timeout:
        raise BenchmarkError("Request exceeded its elapsed time budget")
    return now


def chunks(response, limit, started, clock, timeout):
    received = 0
    while True:
        check_time(started, clock, timeout)
        try:
            # HTTPResponse.read1 returns available bytes, unlike read(n) which
            # may wait for n bytes and distort first-text timing on a live SSE.
            chunk = response.read1(min(READ_BYTES, limit - received + 1))
        except (OSError, urllib.error.URLError) as error:
            raise BenchmarkError("Response read failed or timed out") from error
        check_time(started, clock, timeout)
        received += len(chunk)
        if received > limit:
            raise BenchmarkError("Response exceeds its aggregate byte limit")
        if not chunk:
            return
        yield chunk


def sse_events(response, started, clock, timeout):
    pending = b""
    data = []
    for chunk in chunks(response, MAX_STREAM_BYTES, started, clock, timeout):
        pending += chunk
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            if len(line) > MAX_LINE_BYTES:
                raise BenchmarkError("SSE line exceeds its byte limit")
            try:
                line = line.removesuffix(b"\r").decode("utf-8")
            except UnicodeError as error:
                raise BenchmarkError("SSE is not valid UTF-8") from error
            if not line:
                if data:
                    event = "\n".join(data)
                    data = []
                    yield event
            elif not line.startswith(":"):
                field, separator, value = line.partition(":")
                if field == "data":
                    data.append(value.removeprefix(" ") if separator else "")
        if len(pending) > MAX_LINE_BYTES:
            raise BenchmarkError("SSE line exceeds its byte limit")
    # An unclosed final event is never accepted as a completed OpenAI stream.
    if pending or data:
        raise BenchmarkError("Truncated SSE event")


def validate_usage(value):
    fields = ("prompt_tokens", "completion_tokens", "total_tokens")
    if not isinstance(value, dict) or any(
        type(value.get(field)) is not int or value[field] < 0 for field in fields
    ):
        raise BenchmarkError("Missing or invalid completion usage counts")
    result = {field: value[field] for field in fields}
    if result["total_tokens"] != result["prompt_tokens"] + result["completion_tokens"]:
        raise BenchmarkError("Inconsistent completion usage counts")
    return result


class Client:
    def __init__(self, url, timeout=120, api_key=None):
        self.url = url
        self.timeout = timeout
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = "Bearer " + api_key
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect()
        )

    def open(self, path, payload=None):
        headers = dict(self.headers)
        headers["Accept"] = (
            "application/json" if payload is None else "text/event-stream"
        )
        request = urllib.request.Request(
            self.url + path,
            data=None if payload is None else encode_payload(payload),
            headers=headers,
            method="GET" if payload is None else "POST",
        )
        try:
            response = self.opener.open(request, timeout=self.timeout)
        except urllib.error.HTTPError as error:
            status = error.code
            error.close()
            raise BenchmarkError(
                f"HTTP {status}; run aborted without retries"
            ) from None
        except (urllib.error.URLError, OSError, ValueError) as error:
            raise BenchmarkError(
                "Server connection failed; run aborted without retries"
            ) from error
        if response.getcode() != 200:
            response.close()
            raise BenchmarkError("Non-200 HTTP response; run aborted without retries")
        expected = "application/json" if payload is None else "text/event-stream"
        if response.headers.get_content_type() != expected:
            response.close()
            raise BenchmarkError("Unexpected response content type")
        return response

    def preflight(self, model, context, clock=time.perf_counter):
        started = clock()
        with self.open("/api/ps") as response:
            body = b"".join(
                chunks(response, MAX_METADATA_BYTES, started, clock, self.timeout)
            )
        check_time(started, clock, self.timeout)
        metadata = strict_json(body)
        models = metadata.get("models") if isinstance(metadata, dict) else None
        if not isinstance(models, list):
            raise BenchmarkError("Invalid resident-model inventory")
        matches = [
            entry
            for entry in models
            if isinstance(entry, dict)
            and (entry.get("name") == model or entry.get("model") == model)
        ]
        if len(matches) != 1:
            raise BenchmarkError(
                "Requested exact model must be uniquely resident in /api/ps"
            )
        resident_context = matches[0].get("context_length")
        if (
            type(resident_context) is not int
            or resident_context <= 0
            or resident_context != context
        ):
            raise BenchmarkError(
                "Resident context_length must be known, positive, and match --context"
            )
        # Never copy arbitrary inventory metadata into a report.
        return {"exact_model_resident": True, "context_length": resident_context}

    def sample(self, payload, disconnect=False, clock=time.perf_counter):
        started = clock()
        first_text = None
        output = hashlib.sha256()
        output_bytes = 0
        usage = None
        finish = None
        done = False
        with self.open("/v1/completions", payload) as response:
            for event in sse_events(response, started, clock, self.timeout):
                now = check_time(started, clock, self.timeout)
                if event == "[DONE]":
                    if finish is None or usage is None:
                        raise BenchmarkError(
                            "DONE requires both finish_reason and validated usage"
                        )
                    if disconnect:
                        raise BenchmarkError(
                            "Base completed without a nonempty text delta to disconnect on"
                        )
                    done = True
                    break
                frame = strict_json(event)
                if not isinstance(frame, dict) or "error" in frame:
                    raise BenchmarkError("Invalid or error completion SSE frame")
                if "model" in frame and frame["model"] != payload["model"]:
                    raise BenchmarkError(
                        "Completion model identity differs from requested exact model"
                    )
                if usage is not None:
                    raise BenchmarkError("Unexpected completion data after final usage")
                choices = frame.get("choices")
                if not isinstance(choices, list) or len(choices) > 1:
                    raise BenchmarkError("Expected a single-choice completion stream")
                text = ""
                if choices:
                    choice = choices[0]
                    if (
                        not isinstance(choice, dict)
                        or type(choice.get("index")) is not int
                        or choice["index"] != 0
                        or not isinstance(choice.get("text"), str)
                        or finish is not None
                    ):
                        raise BenchmarkError(
                            "Invalid completion choice or data after finish"
                        )
                    text = choice["text"]
                    reason = choice.get("finish_reason")
                    if reason is not None:
                        if reason not in ("stop", "length", "content_filter"):
                            raise BenchmarkError("Invalid completion finish_reason")
                        finish = reason
                    if text:
                        if first_text is None:
                            first_text = now
                        try:
                            encoded = text.encode("utf-8")
                        except UnicodeError as error:
                            raise BenchmarkError(
                                "Invalid Unicode completion text"
                            ) from error
                        output.update(encoded)
                        output_bytes += len(encoded)
                if frame.get("usage") is not None:
                    if finish is None:
                        raise BenchmarkError(
                            "Completion usage arrived before finish_reason"
                        )
                    usage = validate_usage(frame["usage"])
                    if usage["completion_tokens"] > payload["max_tokens"]:
                        raise BenchmarkError(
                            "Completion usage exceeds the requested output-token limit"
                        )
                if disconnect and text:
                    # Leaving the response context closes the connection. Do not
                    # drain remaining frames or issue an explicit cancel request.
                    break
            else:
                raise BenchmarkError("Completion stream ended without DONE")
        ended = check_time(started, clock, self.timeout)
        return {
            "ttft_ms": None if first_text is None else (first_text - started) * 1000,
            "elapsed_ms": (ended - started) * 1000,
            "output_sha256": output.hexdigest(),
            "output_bytes": output_bytes,
            "output_is_partial": disconnect,
            "usage": usage,
            "finish_reason": finish,
            "done_received": done,
            "client_disconnected": disconnect,
        }


def summarize(pairs):
    summaries = {}
    for condition in ("control", "cancel"):
        samples = [pair[condition]["target"] for pair in pairs]
        summaries[condition] = {}
        for field in ("ttft_ms", "elapsed_ms"):
            values = [sample[field] for sample in samples if sample[field] is not None]
            summaries[condition][field] = {
                "count": len(values),
                "median": statistics.median(values) if values else None,
                "mean": statistics.mean(values) if values else None,
            }
    matched = all(pair["targets_match"] for pair in pairs)
    comparison = {
        "eligible": matched,
        "ttft_control_over_cancel": None,
        "elapsed_control_over_cancel": None,
    }
    if matched:
        for field, ratio in (
            ("ttft_ms", "ttft_control_over_cancel"),
            ("elapsed_ms", "elapsed_control_over_cancel"),
        ):
            control = summaries["control"][field]
            cancel = summaries["cancel"][field]
            if (
                control["count"] == cancel["count"] == len(pairs)
                and cancel["median"] > 0
            ):
                comparison[ratio] = control["median"] / cancel["median"]
    return {"targets": summaries, "comparison": comparison}


def run_pairs(client, base, target, runs):
    pairs = []
    for repetition in range(runs):
        order = ["control", "cancel"] if repetition % 2 == 0 else ["cancel", "control"]
        pair = {"repetition": repetition + 1, "order": order}
        for condition in order:
            priming = client.sample(base, disconnect=condition == "cancel")
            measured = client.sample(target)
            pair[condition] = {"priming_excluded": priming, "target": measured}
        left, right = pair["control"]["target"], pair["cancel"]["target"]
        differences = [
            field
            for field in ("output_sha256", "usage", "finish_reason")
            if left[field] != right[field]
        ]
        pair["mismatch_fields"] = differences
        pair["targets_match"] = not differences
        pairs.append(pair)
    return pairs


def human_report(report):
    lines = [
        "Edit-prediction benchmark: "
        + (report["status"] if report["run"] else "DRY RUN (no network)"),
        f"Model SHA-256: {report['model_sha256']}",
        f"Context: {report['context']} (verification only; never sent as an override)",
        f"Base prompt: {report['prompts']['base']['bytes']} bytes, SHA-256 {report['prompts']['base']['sha256']}",
        f"Target prompt: {report['prompts']['target']['bytes']} bytes, SHA-256 {report['prompts']['target']['sha256']}",
        f"Requests: {report['planned_requests']['priming_excluded']} excluded base/priming + "
        f"{report['planned_requests']['measured_targets']} measured targets; greedy, max_tokens={report['max_tokens']}",
    ]
    if report["run"]:
        for pair in report["pairs"]:
            lines.append(
                f"Pair {pair['repetition']}: {'MATCH' if pair['targets_match'] else 'MISMATCH'}"
                + (
                    " (" + ", ".join(pair["mismatch_fields"]) + ")"
                    if pair["mismatch_fields"]
                    else ""
                )
            )
            for condition in ("control", "cancel"):
                sample = pair[condition]["target"]
                ttft = (
                    "n/a (no text)"
                    if sample["ttft_ms"] is None
                    else f"{sample['ttft_ms']:.3f} ms"
                )
                lines.append(
                    f"  {condition}: first text {ttft}; full elapsed {sample['elapsed_ms']:.3f} ms; "
                    f"prompt tokens={sample['usage']['prompt_tokens']}, output tokens={sample['usage']['completion_tokens']}; "
                    f"finish={sample['finish_reason']}; output SHA-256={sample['output_sha256']}"
                )
        comparison = report["summary"]["comparison"]
        if not comparison["eligible"]:
            lines.append(
                "Target mismatch: speedup ratios suppressed; do not claim a win."
            )
        else:
            lines.append(
                "Median control/cancel ratios (descriptive only): "
                f"first text={comparison['ttft_control_over_cancel']}; elapsed={comparison['elapsed_control_over_cancel']}"
            )
    lines.extend("Note: " + note for note in report["notes"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model", required=True, help="Exact already-resident model name"
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:11438")
    parser.add_argument(
        "--context",
        required=True,
        type=int,
        help="Required resident context; verification only",
    )
    parser.add_argument("--prompt-file", required=True, type=Path)
    parser.add_argument(
        "--next-prompt-file", type=Path, help="Defaults to the exact same base prompt"
    )
    parser.add_argument(
        "--runs", type=int, default=3, help="Paired repetitions, 1..100"
    )
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument(
        "--timeout",
        type=float,
        default=120,
        help="Per-request elapsed budget/socket timeout, 1..3600 seconds",
    )
    parser.add_argument(
        "--api-key-env",
        help="Environment variable containing a bearer key; never reported",
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Send prompts/authentication to a non-loopback origin",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Perform resident-only preflight and sequential inference",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit JSON instead of human-readable stdout"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Exclusively create a JSON report file; never overwrite",
    )
    args = parser.parse_args(argv)
    try:
        if not args.model.strip():
            raise BenchmarkError("Model must be nonempty")
        if (
            not 1 <= args.runs <= 100
            or not 1 <= args.max_tokens < args.context <= 4294967295
        ):
            raise BenchmarkError(
                "Use 1..100 runs and 1 <= max-tokens < context <= u32::MAX"
            )
        if not math.isfinite(args.timeout) or not 1 <= args.timeout <= 3600:
            raise BenchmarkError("Timeout must be finite and within 1..3600 seconds")
        if args.output and args.output.exists():
            raise BenchmarkError("Output already exists; choose a new report path")
        url = base_url(args.base_url, args.allow_remote)
        base_text, base_meta = read_prompt(args.prompt_file)
        if args.next_prompt_file is None:
            target_text, target_meta = base_text, dict(base_meta)
        else:
            target_text, target_meta = read_prompt(args.next_prompt_file)
        base = request_payload(args.model, base_text, args.max_tokens)
        target = request_payload(args.model, target_text, args.max_tokens)
        encode_payload(base)
        encode_payload(target)
        report = {
            "schema_version": 1,
            "run": args.run,
            "status": "planned",
            "endpoint_sha256": digest(url.encode("utf-8")),
            "model_sha256": digest(args.model.encode("utf-8")),
            "context": args.context,
            "runs": args.runs,
            "max_tokens": args.max_tokens,
            "timeout_seconds": args.timeout,
            "sampling": {"temperature": 0, "top_p": 1, "seed": 42},
            "stream_options": {"include_usage": True},
            "prompts": {"base": base_meta, "target": target_meta},
            "planned_requests": {
                "priming_excluded": args.runs * 2,
                "measured_targets": args.runs * 2,
            },
            "pairs": [],
            "notes": NOTES,
        }
        if args.run:
            key = os.environ.get(args.api_key_env) if args.api_key_env else None
            if args.api_key_env and not key:
                raise BenchmarkError("Requested API-key environment variable is empty")
            client = Client(url, args.timeout, key)
            report["preflight"] = client.preflight(args.model, args.context)
            report["pairs"] = run_pairs(client, base, target, args.runs)
            report["summary"] = summarize(report["pairs"])
            report["status"] = (
                "matched" if report["summary"]["comparison"]["eligible"] else "mismatch"
            )
        rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            try:
                with args.output.open("x", encoding="utf-8") as output:
                    output.write(rendered)
            except OSError as error:
                raise BenchmarkError(
                    "Cannot exclusively create the report file"
                ) from error
        print(rendered if args.json else human_report(report), end="")
        return 1 if report["status"] == "mismatch" else 0
    except (BenchmarkError, OSError, UnicodeError, ValueError) as error:
        message = (
            str(error)
            if isinstance(error, BenchmarkError)
            else "Invalid input or report I/O failure"
        )
        parser.exit(2, f"benchmark-edits: {message}\n")


if __name__ == "__main__":
    raise SystemExit(main())
