#!/usr/bin/env python3
"""Exercise the real ACP executable without installing clients or downloading models.

Pass --model NAME to also run inference with an already-installed local model.
This verifies the protocol and a response, not the model's coding quality.
"""
import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import tempfile
import threading


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--tokens", default="256")
    parser.add_argument("--transcript", type=Path, help="Write protocol records to a new JSONL file")
    args = parser.parse_args()
    transcript = args.transcript.open("x") if args.transcript else None
    command = [str(args.binary.resolve()), "a"]
    if args.model:
        command += ["-m", args.model, "-c", "8192", "-ts", args.tokens]
    with tempfile.TemporaryDirectory(prefix="lma-acp-") as directory:
        with open(Path(directory) / "stderr.log", "wb") as diagnostics:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=diagnostics, cwd=directory,
                                       env=dict(os.environ, LMA_ACP_SESSION_DIR=str(Path(directory) / "sessions")))
            records = queue.Queue()

            def reader():
                try:
                    for line in process.stdout:
                        value = json.loads(line)
                        if transcript:
                            transcript.write(json.dumps(value) + "\n")
                            transcript.flush()
                        records.put(value)
                except Exception as error:
                    records.put(error)
                finally:
                    records.put(EOFError("Agent disconnected"))

            reader_thread = threading.Thread(target=reader, daemon=True)
            reader_thread.start()
            updates = []

            def send(value):
                process.stdin.write((json.dumps(dict(jsonrpc="2.0", **value)) + "\n").encode())
                process.stdin.flush()

            def response(identifier, timeout=120, error_code=None):
                while True:
                    record = records.get(timeout=timeout)
                    if isinstance(record, Exception):
                        raise record
                    if record.get("method") == "session/request_permission":
                        # A smoke prompt must never perform actions on its own.
                        send(dict(id=record["id"], result={"outcome": {
                            "outcome": "selected", "optionId": "reject-once"}}))
                    elif record.get("method"):
                        updates.append(record)
                    elif record.get("id") == identifier:
                        if error_code is not None:
                            assert record.get("error", {}).get("code") == error_code, record
                            return record["error"]
                        if "error" in record:
                            raise AssertionError(record["error"])
                        return record["result"]

            try:
                send(dict(id="init", method="initialize", params={"protocolVersion": 2,
                          "clientInfo": {"name": "lma-acp-smoke", "version": "1"},
                          "clientCapabilities": {}}))
                initialized = response("init")
                assert initialized["protocolVersion"] == 1
                assert initialized["agentInfo"]["name"] == "lma"
                assert initialized["authMethods"] == []
                send(dict(id="new", method="session/new", params={"cwd": directory, "mcpServers": []}))
                session = response("new")
                assert session["sessionId"]
                assert session["modes"]["currentModeId"] == "ask"
                resume = {"sessionId": session["sessionId"], "cwd": directory}
                send(dict(id="bad-resume", method="session/resume",
                          params=dict(resume, mcpServers="not an array")))
                response("bad-resume", error_code=-32602)
                send(dict(id="resume", method="session/resume", params=dict(resume, mcpServers=[])))
                assert response("resume")["modes"]["currentModeId"] == "ask"
                send(dict(id="plan", method="session/set_mode", params={"sessionId": session["sessionId"], "modeId": "plan"}))
                response("plan")
                if args.model:
                    send(dict(id="prompt", method="session/prompt", params={"sessionId": session["sessionId"],
                              "prompt": [{"type": "text", "text": "Reply with the word hello. Do not use any tools."}]}))
                    result = response("prompt", timeout=360)
                    assert result["stopReason"] in ("end_turn", "max_tokens", "max_turn_requests")
                    chunks = [u["params"]["update"].get("content", {}).get("text", "") for u in updates]
                    assert any(chunks), "Expected an assistant text update"
                    print("Inference response:", "".join(chunks)[:160])
                process.stdin.close()
                assert process.wait(timeout=30) == 0
                print("ACP stdio initialization, version negotiation, sessions, modes, and clean shutdown passed")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                reader_thread.join(timeout=5)
                if transcript:
                    transcript.close()


if __name__ == "__main__":
    main()
