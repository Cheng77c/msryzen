"""Run in a fresh process (sse-starlette keeps per-process state tied to the first event loop):
``python _stream_probe.py <gated|plain|oldreplay> <runs/stream|runs/wait>`` prints the number of events
a client receives from an in-process uvicorn answering a JSON POST with a stream."""
import asyncio
import socket
import sys

import httpx
import uvicorn
from fastapi import FastAPI, Request
from starlette.responses import StreamingResponse

from langgraph_api.sse import EventSourceResponse
from topdown_agent.api import thread_gate

A = "11111111-1111-1111-1111-111111111111"


def make(mode: str) -> FastAPI:
    app = FastAPI()

    @app.post("/threads/{thread_id}/runs/stream")
    async def stream(thread_id: str, request: Request):
        await request.json()

        async def gen():
            for i in range(5):
                await asyncio.sleep(0.05)
                yield (b"values", {"i": i})
        return EventSourceResponse(gen())

    @app.post("/threads/{thread_id}/runs/wait")
    async def wait(thread_id: str, request: Request):
        await request.json()

        async def body():
            for i in range(5):
                await asyncio.sleep(0.05)
                yield b"event: values\n"
        return StreamingResponse(body(), media_type="application/json")
    if mode == "oldreplay":                    # the 848e5ad8 behaviour: a made-up disconnect once the body is spent
        real = thread_gate.ThreadWriteGate._thread_in_request

        async def old(self, scope, receive, path):
            tid, _r, empty = await real(self, scope, receive, path)
            sent = False

            async def replay():
                nonlocal sent
                if sent:
                    return {"type": "http.disconnect"}
                sent = True
                return {"type": "http.request", "body": b"{}", "more_body": False}
            return tid, replay, empty
        thread_gate.ThreadWriteGate._thread_in_request = old
    if mode in ("gated", "oldreplay"):
        app.add_middleware(thread_gate.ThreadWriteGate)
    return app


async def main(mode: str, path: str) -> None:
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    server = uvicorn.Server(uvicorn.Config(make(mode), host="127.0.0.1", port=port, log_level="critical"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False) as c:
            r = await c.post(f"/threads/{A}/{path}", json={"assistant_id": "a", "input": {}})
            print(sum(1 for line in r.text.splitlines() if line.startswith("event: values")))
    except Exception as exc:  # noqa: BLE001
        print(f"CUT {type(exc).__name__}")
    finally:
        server.should_exit = True
        await task


asyncio.run(main(sys.argv[1], sys.argv[2]))
