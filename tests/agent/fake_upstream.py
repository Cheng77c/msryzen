"""A 127.0.0.1 fake vendor endpoint for model-provider tests; no real vendor, no real key."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeUpstream:
    """``routes`` maps a path to ``fn(request) -> (status, headers, body)``; every request is recorded."""

    def __init__(self):
        self.routes, self.requests = {}, []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self):
                length = int(self.headers.get("content-length") or 0)
                body = self.rfile.read(length) if length else b""
                path = self.path.split("?")[0]
                req = dict(method=self.command, path=path, query=self.path.partition("?")[2],
                           headers={k.lower(): v for k, v in self.headers.items()}, body=body)
                owner.requests.append(req)
                fn = owner.routes.get(path)
                status, headers, payload = fn(req) if fn else (404, {}, b"{}")
                if isinstance(payload, (dict, list)):
                    payload = json.dumps(payload).encode()
                    headers = {"content-type": "application/json", **headers}
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                try:
                    self.wfile.write(payload)
                except OSError:
                    pass

            do_GET = do_POST = _serve

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def sse(*chunks: dict) -> bytes:
    return b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks) + b"data: [DONE]\n\n"


def chunk(delta: dict, finish: str | None = None) -> dict:
    return {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def chat_reply(text: str = "OK") -> bytes:
    return sse(chunk({"role": "assistant", "content": text}), chunk({}, "stop"))


def tool_reply(reasoning: str | None = None) -> bytes:
    call = {"index": 0, "id": "call_1", "type": "function",
            "function": {"name": "record_number", "arguments": '{"value": 7}'}}
    first = {"role": "assistant", "content": "", **({"reasoning_content": reasoning} if reasoning else {})}
    return sse(chunk(first), chunk({"tool_calls": [call]}), chunk({}, "tool_calls"))
