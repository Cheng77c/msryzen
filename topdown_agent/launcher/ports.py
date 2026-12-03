"""Loopback port-group selection and persistence for the msryzen launcher."""
from __future__ import annotations

import socket
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from topdown_agent.common.atomic import write_json_atomic
from topdown_agent.common.jsonio import StateFileCorrupt, read_json
from topdown_agent.launcher.paths import LauncherError

BASE_PORT = 51000
GROUP_STRIDE = 10
FRONTEND_OFFSET = 3
BACKEND_OFFSET = 4
VIEWER_OFFSET = 5
MAX_PORT_GROUPS = 100

PortProbe = Callable[[int], bool]


@dataclass(frozen=True)
class PortSet:
    """Coordinated loopback TCP ports for one msryzen instance."""

    base: int
    frontend: int
    backend: int
    viewer: int

    @classmethod
    def from_base(cls, base: int) -> PortSet:
        """Build a port group using the fixed +3/+4/+5 offsets from ``base``."""
        return cls(
            base=base,
            frontend=base + FRONTEND_OFFSET,
            backend=base + BACKEND_OFFSET,
            viewer=base + VIEWER_OFFSET,
        )

    def as_dict(self) -> dict[str, int]:
        """Serialize port numbers for ``ports.json`` and status records."""
        return {
            "base": self.base,
            "frontend": self.frontend,
            "backend": self.backend,
            "viewer": self.viewer,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> PortSet:
        """Deserialize a ``PortSet`` from a persisted JSON mapping."""
        return cls(
            base=int(data["base"]),  # type: ignore[arg-type]  reason: validated at caller boundary
            frontend=int(data["frontend"]),  # type: ignore[arg-type]  reason: validated at caller boundary
            backend=int(data["backend"]),  # type: ignore[arg-type]  reason: validated at caller boundary
            viewer=int(data["viewer"]),  # type: ignore[arg-type]  reason: validated at caller boundary
        )


def is_port_free(port: int) -> bool:
    """Return True when ``127.0.0.1:<port>`` can be bound without conflict."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def select_port_group(
    *,
    probe: PortProbe = is_port_free,
    base: int = BASE_PORT,
    stride: int = GROUP_STRIDE,
    max_groups: int = MAX_PORT_GROUPS,
) -> PortSet:
    """Find the first port group where frontend (+3), backend (+4), and viewer (+5) are all free."""
    for step in range(max_groups):
        candidate = PortSet.from_base(base + step * stride)
        if candidate.viewer > 65535:
            break
        if all(probe(port) for port in (candidate.frontend, candidate.backend, candidate.viewer)):
            return candidate
    raise LauncherError(f"no free port group found starting at {base} (checked {max_groups} groups)")


def write_ports(path: Path, ports: PortSet, pg_sock_dir: Path) -> None:
    """Atomically write ``ports.json`` with the selected TCP ports and PG socket directory."""
    payload = {
        **ports.as_dict(),
        "pg_socket_dir": str(pg_sock_dir),
    }
    write_json_atomic(path, payload)


def read_ports(path: Path) -> tuple[PortSet, Path] | None:
    """Read ``ports.json``, returning None when missing or unreadable."""
    try:
        data = read_json(path, missing_ok=True, expected_type=dict)
    except StateFileCorrupt:
        return None
    if data is None:
        return None
    try:
        ports = PortSet.from_dict(data)
        sock = Path(str(data["pg_socket_dir"]))
    except (KeyError, TypeError, ValueError):
        return None
    return ports, sock
