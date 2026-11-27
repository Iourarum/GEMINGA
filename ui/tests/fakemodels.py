"""Model endpoints played back on this machine, for the Console's tests: an OpenAI-compatible
`/chat/completions` and Anthropic's `/messages`, both streaming server-sent events the way the
real ones do, tool calls included. Each answers from a script, and records what it was sent."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeModel:
    """A script of answers (one per request) and the requests that came."""

    def __init__(self, protocol: str = "openai", script=None, models=("fake-1", "fake-2"), refuse_tools=False,
                 delay: float = 0.0):
        self.protocol = protocol
        self.script = list(script or [])
        self.models = list(models)
        self.refuse_tools = refuse_tools
        self.delay = delay
        self.requests: list = []
        self.headers: list = []
        owner = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _json(self, status, obj):
                b = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                owner.headers.append(dict(self.headers))
                if self.path.endswith("/models"):
                    return self._json(200, {"object": "list", "data": [{"id": m, "object": "model"} for m in owner.models]})
                self._json(404, {"error": {"message": "no such path"}})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                owner.requests.append(body)
                owner.headers.append(dict(self.headers))
                if owner.refuse_tools and body.get("tools"):
                    return self._json(400, {"error": {"message": "tools is not supported for this model",
                                                      "type": "invalid_request_error"}})
                if not owner.script:
                    return self._json(500, {"error": {"message": "the script ran out"}})
                step = owner.script.pop(0)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                events = owner._openai(step) if owner.protocol == "openai" else owner._anthropic(step)
                try:
                    for ev in events:
                        self.wfile.write(ev.encode())
                        self.wfile.flush()
                        if owner.delay:
                            time.sleep(owner.delay)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                self.close_connection = True

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    # ---- the wire formats ----
    @staticmethod
    def _chunks(s: str, n: int = 7) -> list:
        return [s[i:i + n] for i in range(0, len(s), n)] or [""]

    def _openai(self, step: dict):
        def ev(delta, finish=None):
            d = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": "fake-1",
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            return f"data: {json.dumps(d)}\n\n"
        yield ev({"role": "assistant", "content": ""})
        for piece in self._chunks(step.get("text") or ""):
            if piece:
                yield ev({"content": piece})
        for i, call in enumerate(step.get("tools") or []):
            args = json.dumps(call["arguments"])
            yield ev({"tool_calls": [{"index": i, "id": f"call_{i}", "type": "function",
                                      "function": {"name": call["name"], "arguments": ""}}]})
            for piece in self._chunks(args, 11):
                yield ev({"tool_calls": [{"index": i, "function": {"arguments": piece}}]})
        yield ev({}, "tool_calls" if step.get("tools") else "stop")
        yield "data: [DONE]\n\n"

    def _anthropic(self, step: dict):
        def ev(name, d):
            return f"event: {name}\ndata: {json.dumps(d)}\n\n"
        yield ev("message_start", {"type": "message_start", "message": {"id": "msg_1", "type": "message",
                                                                         "role": "assistant", "content": []}})
        idx = 0
        if step.get("text"):
            yield ev("content_block_start", {"type": "content_block_start", "index": idx,
                                             "content_block": {"type": "text", "text": ""}})
            yield ": a comment line, which a reader skips\n\n"
            for piece in self._chunks(step["text"]):
                yield ev("content_block_delta", {"type": "content_block_delta", "index": idx,
                                                 "delta": {"type": "text_delta", "text": piece}})
            yield ev("content_block_stop", {"type": "content_block_stop", "index": idx})
            idx += 1
        for i, call in enumerate(step.get("tools") or []):
            yield ev("content_block_start", {"type": "content_block_start", "index": idx,
                                             "content_block": {"type": "tool_use", "id": f"toolu_{i}",
                                                               "name": call["name"], "input": {}}})
            for piece in self._chunks(json.dumps(call["arguments"]), 9):
                yield ev("content_block_delta", {"type": "content_block_delta", "index": idx,
                                                 "delta": {"type": "input_json_delta", "partial_json": piece}})
            yield ev("content_block_stop", {"type": "content_block_stop", "index": idx})
            idx += 1
        yield ev("message_delta", {"type": "message_delta",
                                   "delta": {"stop_reason": "tool_use" if step.get("tools") else "end_turn"}})
        yield ev("message_stop", {"type": "message_stop"})
