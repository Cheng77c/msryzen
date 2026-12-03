"""JSON responses are gzipped; event streams and raw downloads are not."""
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse, Response, StreamingResponse
from fastapi.testclient import TestClient
from starlette.middleware.gzip import GZipMiddleware

from topdown_agent.api.app import GZIP_EXCLUDED, app


def test_the_app_compresses_and_the_token_check_stays_outermost():
    names = [m.cls.__name__ for m in app.user_middleware]
    assert "GZipMiddleware" in names
    assert names[0] == "DesktopTokenMiddleware"          # outermost
    gz = next(m for m in app.user_middleware if m.cls is GZipMiddleware)
    assert "text/event-stream" in gz.kwargs["exclude_content_types"]


def test_what_is_and_is_not_compressed():
    probe = FastAPI()
    probe.add_middleware(GZipMiddleware, minimum_size=1024, exclude_content_types=GZIP_EXCLUDED)
    body = '{"messages": "' + "x" * 50_000 + '"}'

    @probe.get("/json")
    def json_route():
        return Response(body, media_type="application/json")

    @probe.get("/sse")
    def sse_route():
        return StreamingResponse(iter([b"data: " + b"x" * 5000 + b"\n\n"]),
                                 media_type="text/event-stream")

    @probe.get("/file")
    def file_route():
        return Response(b"\0" * 50_000, media_type="application/octet-stream")

    @probe.get("/tiny")
    def tiny_route():
        return PlainTextResponse("ok")

    c = TestClient(probe)
    h = {"Accept-Encoding": "gzip"}
    assert c.get("/json", headers=h).headers.get("content-encoding") == "gzip"
    assert "content-encoding" not in c.get("/sse", headers=h).headers
    assert "content-encoding" not in c.get("/file", headers=h).headers
    assert "content-encoding" not in c.get("/tiny", headers=h).headers


def test_cors_sits_outside_the_write_gate_and_inside_the_token_check():
    names = [m.cls.__name__ for m in app.user_middleware]
    assert names.index("CORSMiddleware") < names.index("ThreadWriteGate")   # the gate's 409 gets the headers
    assert names.index("DesktopTokenMiddleware") < names.index("CORSMiddleware")
