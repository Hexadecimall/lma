"""Model-free regression tests for resident-only edit/cancellation measurements."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
import urllib.error
from email.message import Message
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "lma_benchmark_edits", Path(__file__).with_name("benchmark_edits.py")
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def frame(text="", finish=None):
    return {
        "model": "fixture:test",
        "choices": [{"index": 0, "text": text, "finish_reason": finish}],
    }


def usage():
    return {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}


def events(*records):
    return [
        b"data: "
        + (record.encode() if isinstance(record, str) else json.dumps(record).encode())
        + b"\n\n"
        for record in records
    ]


class Response:
    def __init__(self, pieces, content_type="text/event-stream"):
        self.pieces = list(pieces)
        self.headers = Message()
        self.headers["Content-Type"] = content_type
        self.closed = False
        self.reads = 0
        self.now = 0.0

    def getcode(self):
        return 200

    def read1(self, size):
        self.reads += 1
        self.now += 0.1
        if not self.pieces:
            return b""
        value = self.pieces.pop(0)
        if len(value) > size:
            self.pieces.insert(0, value[size:])
        return value[:size]

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class EditBenchmarkTests(unittest.TestCase):
    def client(self, pieces):
        response = Response(pieces)
        client = bench.Client("http://127.0.0.1:1")
        client.open = lambda *args: response
        return client, response

    def payload(self):
        return bench.request_payload("fixture:test", "private FIM prompt", 16)

    def complete(self):
        return events(
            frame(),
            frame("private result"),
            frame("", "stop"),
            {"choices": [], "usage": usage()},
            "[DONE]",
        )

    def test_real_text_time_usage_hash_and_private_content(self):
        client, response = self.client(self.complete())
        result = client.sample(self.payload(), clock=lambda: response.now)
        self.assertAlmostEqual(result["ttft_ms"], 200)
        self.assertAlmostEqual(result["elapsed_ms"], 500)
        self.assertEqual(result["usage"], usage())
        self.assertTrue(result["done_received"])
        self.assertEqual(result["output_sha256"], bench.digest(b"private result"))
        self.assertNotIn("private", json.dumps(result))
        self.assertTrue(response.closed)

    def test_disconnect_closes_after_first_text_without_draining(self):
        client, response = self.client(self.complete())
        result = client.sample(
            self.payload(), disconnect=True, clock=lambda: response.now
        )
        self.assertEqual(response.reads, 2)
        self.assertTrue(response.closed)
        self.assertTrue(result["client_disconnected"])
        self.assertTrue(result["output_is_partial"])
        self.assertFalse(result["done_received"])
        self.assertIsNone(result["usage"])

    def test_bad_incomplete_or_mismatched_streams_fail_closed(self):
        cases = [
            events(frame("x")),
            events(frame("x"), frame("", "stop"), "[DONE]"),
            events({"error": {"message": "private server detail"}}),
            events({"model": "other", "choices": []}),
            events(frame("", "stop"), frame("text after finish")),
            events(
                frame("", "stop"),
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": True,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                },
            ),
            events(
                frame("", "stop"),
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 17,
                        "total_tokens": 22,
                    },
                },
            ),
            [b"data: [DONE]"],
            events("not JSON"),
        ]
        for pieces in cases:
            with self.subTest(pieces=pieces):
                client, response = self.client(pieces)
                with self.assertRaises(bench.BenchmarkError):
                    client.sample(self.payload())
                self.assertTrue(response.closed)

    def test_no_visible_text_means_no_invented_first_text_time(self):
        client, _ = self.client(
            events(frame("", "stop"), {"choices": [], "usage": usage()}, "[DONE]")
        )
        self.assertIsNone(client.sample(self.payload())["ttft_ms"])
        client, _ = self.client(
            events(frame("", "stop"), {"choices": [], "usage": usage()}, "[DONE]")
        )
        with self.assertRaises(bench.BenchmarkError):
            client.sample(self.payload(), disconnect=True)

    def test_stream_byte_line_and_elapsed_bounds(self):
        client, _ = self.client([b"x" * 40])
        with (
            patch.object(bench, "MAX_LINE_BYTES", 16),
            self.assertRaises(bench.BenchmarkError),
        ):
            client.sample(self.payload())
        client, _ = self.client(self.complete())
        with (
            patch.object(bench, "MAX_STREAM_BYTES", 16),
            self.assertRaises(bench.BenchmarkError),
        ):
            client.sample(self.payload())
        client, response = self.client(self.complete())
        client.timeout = 0.05
        with self.assertRaises(bench.BenchmarkError):
            client.sample(self.payload(), clock=lambda: response.now)

    def test_preflight_is_resident_only_and_context_exact(self):
        for resident_context in [None, True, "4096", 2048, 0, -1]:
            response = Response(
                [
                    json.dumps(
                        {
                            "models": [
                                {
                                    "name": "fixture:test",
                                    "context_length": resident_context,
                                }
                            ]
                        }
                    ).encode()
                ]
            )
            client = bench.Client("http://127.0.0.1:1")
            calls = []
            client.open = lambda path: (calls.append(path), response)[1]
            with (
                self.subTest(context=resident_context),
                self.assertRaises(bench.BenchmarkError),
            ):
                client.preflight("fixture:test", 4096)
            self.assertEqual(calls, ["/api/ps"])
        client = bench.Client("http://127.0.0.1:1")
        client.open = lambda path: Response(
            [b'{"models":[{"name":"fixture:test","context_length":4096}]}']
        )
        self.assertEqual(
            client.preflight("fixture:test", 4096),
            {"exact_model_resident": True, "context_length": 4096},
        )
        with self.assertRaises(bench.BenchmarkError):
            client.preflight("fixture", 4096)

    def test_transport_rejects_redirects_and_does_not_retry_busy(self):
        client = bench.Client("http://127.0.0.1:1", api_key="secret-value")
        error = urllib.error.HTTPError(
            client.url, 429, "private", {}, io.BytesIO(b"secret body")
        )
        with patch.object(client.opener, "open", side_effect=error) as opened:
            with self.assertRaisesRegex(bench.BenchmarkError, "HTTP 429") as caught:
                client.open("/v1/completions", self.payload())
            self.assertEqual(opened.call_count, 1)
            self.assertNotIn("secret", str(caught.exception))
        with self.assertRaises(bench.BenchmarkError):
            bench.NoRedirect().redirect_request(
                None, None, 302, "", {}, "http://example.com"
            )

    def test_urls_are_local_origins_without_credentials_or_api_paths(self):
        for value in [
            "http://example.com",
            "http://user:pass@localhost",
            "http://localhost/v1",
            "file:///tmp/a",
            "http://localhost?key=secret",
            "http://localhost:0",
        ]:
            with self.subTest(value=value), self.assertRaises(bench.BenchmarkError):
                bench.base_url(value)
        for value in ["http://127.0.0.1:1", "http://localhost:1", "http://[::1]:1"]:
            self.assertEqual(bench.base_url(value), value)
        self.assertEqual(
            bench.base_url("https://example.com", True), "https://example.com"
        )

    def test_pairs_are_immediate_alternate_order_and_suppress_mismatched_ratios(self):
        class FakeClient:
            def __init__(self):
                self.flags = []

            def sample(self, payload, disconnect=False):
                self.flags.append(disconnect)
                return {
                    "ttft_ms": 20,
                    "elapsed_ms": 30,
                    "usage": usage(),
                    "output_sha256": "same",
                    "finish_reason": "stop",
                }

        client = FakeClient()
        pairs = bench.run_pairs(client, {}, {}, 2)
        self.assertEqual(
            client.flags, [False, False, True, False, True, False, False, False]
        )
        self.assertEqual(pairs[1]["order"], ["cancel", "control"])
        self.assertTrue(bench.summarize(pairs)["comparison"]["eligible"])
        pairs[0]["targets_match"] = False
        comparison = bench.summarize(pairs)["comparison"]
        self.assertFalse(comparison["eligible"])
        self.assertIsNone(comparison["ttft_control_over_cancel"])
        self.assertIsNone(comparison["elapsed_control_over_cancel"])

    def test_dry_run_is_human_and_network_free_with_exact_prompt_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            prompt = Path(directory) / "base.fim"
            data = b"<|fim_prefix|>private\r\ncode\n<|fim_suffix|>\n"
            prompt.write_bytes(data)
            args = [
                "--model",
                "fixture:test",
                "--context",
                "4096",
                "--prompt-file",
                str(prompt),
            ]
            for json_output in [False, True]:
                stdout = io.StringIO()
                with (
                    contextlib.redirect_stdout(stdout),
                    patch.object(
                        bench, "Client", side_effect=AssertionError("network")
                    ),
                ):
                    self.assertEqual(
                        bench.main(args + (["--json"] if json_output else [])), 0
                    )
                text = stdout.getvalue()
                self.assertNotIn("private", text)
                self.assertNotIn(str(prompt), text)
                if json_output:
                    report = json.loads(text)
                    self.assertEqual(
                        report["prompts"]["base"]["sha256"], bench.digest(data)
                    )
                    self.assertEqual(report["prompts"]["base"]["bytes"], len(data))
                else:
                    self.assertIn("DRY RUN (no network)", text)
                    self.assertFalse(text.lstrip().startswith("{"))
            self.assertEqual(bench.read_prompt(prompt)[0].encode(), data)
            report = Path(directory) / "existing.json"
            report.write_text("keep me")
            with (
                patch.object(bench, "Client", side_effect=AssertionError("network")),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as result:
                    bench.main(args + ["--run", "--output", str(report)])
                self.assertEqual(result.exception.code, 2)
            self.assertEqual(report.read_text(), "keep me")

    def test_payload_does_not_reconfigure_model_and_encoded_size_is_bounded(self):
        payload = self.payload()
        self.assertEqual(payload["prompt"], "private FIM prompt")
        for key in ["num_ctx", "options", "keep_alive", "tools", "messages"]:
            self.assertNotIn(key, payload)
        self.assertEqual(payload["stream_options"], {"include_usage": True})
        with self.assertRaises(bench.BenchmarkError):
            bench.encode_payload(
                bench.request_payload("fixture:test", "\0" * 200000, 16)
            )


if __name__ == "__main__":
    unittest.main()
