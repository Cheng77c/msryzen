"""The forwarder that runs *inside* a sandbox: 127.0.0.1:<port> → Unix socket.

pip, curl, the JVM and every other client speak `host:port` proxies, not Unix
sockets, so the socket bound in from the host needs a TCP face. This is that
face — stdlib only, no socat (the host does not have it), and small enough to
read in one sitting.

It binds and listens *before* forking, then the parent exits 0. So the caller
gets a synchronous contract: when this command returns, the port is accepting.
The alternative — background it and sleep, as the spike did — is a race whose
losing side is a `curl: (7) Connection refused` that looks like a policy denial.

The daemon does not need to clean itself up. It lives in the sandbox's PID
namespace, and when the sandbox's init exits the kernel takes the namespace and
everything in it. Its stdio is redirected to /dev/null so it never holds the
capture pipe open past the real command's exit.
"""
from __future__ import annotations

import asyncio
import os
import socket
import sys

BACKLOG = 128
# The reason travels in a header as well as in the body, because `curl -sI`
# prints only the headers — and a bare 502 is what made an agent conclude the
# internet was unreachable and give up on the download it had been sent to test.
# Kept in step with service/netproxy.EGRESS_* by a test rather than by a
# shared constant: this module runs *inside* the sandbox, where the deployment
# tree it would import from has been replaced by a tmpfs.
_BAD_GATEWAY = (b"HTTP/1.1 502 Bad Gateway\r\n"
                b"X-Sandbox-Egress: proxy-unreachable\r\n"
                b"Content-Length: 38\r\n"
                b"Connection: close\r\n\r\nsandbox proxy socket is not reachable\n")


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while True:
            chunk = await reader.read(65536)
            if not chunk:
                break
            writer.write(chunk)
            await writer.drain()
    except OSError:
        pass
    finally:
        if not writer.is_closing():
            writer.close()


def _serve(listener: socket.socket, socket_path: str) -> None:
    async def handle(reader: asyncio.StreamReader,
                     writer: asyncio.StreamWriter) -> None:
        try:
            upstream_reader, upstream_writer = await asyncio.open_unix_connection(
                socket_path)
        except OSError:
            # An immediate, readable failure. Without it the client waits for a
            # tunnel that will never open and reports a timeout, which reads as
            # a slow network rather than a missing proxy.
            writer.write(_BAD_GATEWAY)
            try:
                await writer.drain()
            except OSError:
                pass
            writer.close()
            return
        await asyncio.gather(_pipe(reader, upstream_writer),
                             _pipe(upstream_reader, writer))

    async def main() -> None:
        server = await asyncio.start_server(handle, sock=listener)
        async with server:
            await server.serve_forever()

    asyncio.run(main())


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: sandbox_bridge.py <unix-socket> <tcp-port>", file=sys.stderr)
        return 2
    socket_path, port = argv[1], int(argv[2])
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind(("127.0.0.1", port))
        listener.listen(BACKLOG)
    except OSError as exc:
        print(f"sandbox bridge: cannot listen on 127.0.0.1:{port}: {exc}",
              file=sys.stderr)
        return 1
    if os.fork():
        # The parent returns as soon as the listener exists, so the shell that
        # called it may run the real command straight away.
        os._exit(0)
    os.setsid()
    devnull = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(devnull, fd)
    _serve(listener, socket_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
