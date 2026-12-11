"""Confirmation records and discovery tests for installed programs."""
from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from topdown_agent.service import pack_check, tool_discovery, trust

# A program that exists here: Windows has no /bin/true (as in test_tool_management).
TRUE = sys.executable if sys.platform == "win32" else "/bin/true"


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    monkeypatch.delenv(trust.ENV_TRUST_DIR, raising=False)
    trust._HASH_CACHE.clear()


def _program(root: Path, rel: str, content: bytes | None = None) -> str:
    """A real, runnable program at `root/rel` (a copy of /bin/true unless content is given)."""
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if content is None:
        shutil.copy2(TRUE, p)
    else:
        p.write_bytes(content)
        p.chmod(0o755)
    return str(p)


# ── 1. confirmation records ──────────────────────────────────────────────

_WRITERS = frozenset({"confirm", "revoke", "_write", "_revoked_content_save", "_revoked_content_forget"})


def trust_writer_violations(source: str, rel: str) -> list[str]:
    """Where `source` (a module at `rel`, relative to topdown_agent/) reaches the trust record writers
    other than the ways allowed. The trust module is followed through `import ... trust [as X]`,
    `from x import trust [as X]` and a dotted `x.trust`; a writer through `from x.trust import w`,
    `getattr(trust, "w")` (or a computed name), `importlib.import_module("...trust")`."""
    import ast
    if rel == "service/trust.py":
        return []
    allowed = {"api/tools_meta.py": {"confirm", "revoke"}}.get(rel, set())
    tree = ast.parse(source)
    aliases: set[str] = set()
    out: list[str] = []

    def bad(node: ast.AST, what: str) -> None:
        out.append(f"{rel}:{getattr(node, 'lineno', 0)} {what}")

    def is_trust(e: ast.AST) -> bool:
        return (isinstance(e, ast.Name) and e.id in aliases) or (isinstance(e, ast.Attribute) and e.attr == "trust")

    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[-1] == "trust":
                    aliases.add(a.asname or a.name.split(".")[0])
        elif isinstance(n, ast.ImportFrom):
            if (n.module or "").split(".")[-1] == "trust":
                for a in n.names:
                    if a.name == "*" or a.name in _WRITERS:
                        bad(n, f"imports the writer {a.name!r}")
            else:
                aliases.update(a.asname or a.name for a in n.names if a.name == "trust")

    for _ in range(3):                           # `T = trust`, `U = T`: aliases by assignment
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and is_trust(n.value):
                aliases.update(t.id for t in n.targets if isinstance(t, ast.Name))

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.Attribute) and is_trust(node.value) and node.attr in _WRITERS:
            if node.attr not in allowed:
                bad(node, f"trust.{node.attr}")
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id == "getattr" and len(node.args) >= 2:
                arg = node.args[1]
                literal = isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                if (literal and arg.value in _WRITERS) or (not literal and is_trust(node.args[0])):
                    bad(node, "getattr on a record writer")
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name in ("import_module", "__import__") and any(
                    isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.split(".")[-1] == "trust"
                    for a in node.args):
                bad(node, "imports trust by name")
        for ch in ast.iter_child_nodes(node):
            visit(ch)

    visit(tree)
    return out


class TestRecords:
    def test_confirm_binds_path_hash_size_mtime(self, tmp_path):
        exe = _program(tmp_path, "Programs/MaxQuant/MaxQuantCmd")
        rec = trust.confirm(exe, label="MaxQuant")
        st = os.stat(exe)
        assert (rec.path, rec.size, rec.mtime_ns) == (os.path.realpath(exe), st.st_size, st.st_mtime_ns)
        assert rec.sha256 == trust.file_sha256(exe)
        assert trust.program_state(exe) == (trust.CONFIRMED, rec)

    def test_default_location_is_under_the_protected_registry(self, tmp_path):
        exe = _program(tmp_path, "p/tool")
        trust.confirm(exe)
        root = tmp_path / "studio" / ".msryzen/state/registry" / "trust"
        assert [p.suffix for p in root.glob("*.json")] == [".json"]
        from topdown_agent.agent.mcp import policy as mcp_policy
        assert mcp_policy.is_protected_config(root / "x.json")

    def test_location_is_configurable(self, tmp_path, monkeypatch):
        """S2E / stage 4 point it at state.<generation>/trust (design §6.1)."""
        monkeypatch.setenv(trust.ENV_TRUST_DIR, str(tmp_path / "state.7" / "trust"))
        exe = _program(tmp_path, "p/tool")
        trust.confirm(exe)
        assert len(list((tmp_path / "state.7" / "trust").glob("*.json"))) == 1
        assert not (tmp_path / "studio" / ".msryzen/state/registry" / "trust").exists()

    def test_a_changed_file_invalidates_the_record(self, tmp_path):
        exe = _program(tmp_path, "p/tool")
        trust.confirm(exe)
        Path(exe).write_bytes(Path(exe).read_bytes() + b"\0")        # swapped for another file
        assert trust.program_state(exe)[0] == trust.STALE

    def test_same_bytes_new_mtime_invalidates_too(self, tmp_path):
        exe = _program(tmp_path, "p/tool")
        trust.confirm(exe)
        st = os.stat(exe)
        os.utime(exe, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        assert trust.program_state(exe)[0] == trust.STALE

    def test_same_size_same_mtime_different_bytes_is_caught_by_the_hash(self, tmp_path):
        exe = _program(tmp_path, "p/tool", b"A" * 64)
        trust.confirm(exe)
        st = os.stat(exe)
        Path(exe).write_bytes(b"B" * 64)
        os.utime(exe, ns=(st.st_atime_ns, st.st_mtime_ns))
        trust._HASH_CACHE.clear()     # a cold process: the cache must not be what decides
        assert trust.program_state(exe)[0] == trust.STALE

    def test_a_moved_program_is_unconfirmed_and_its_old_record_stale(self, tmp_path):
        exe = _program(tmp_path, "old/tool")
        trust.confirm(exe)
        new = tmp_path / "new" / "tool"
        new.parent.mkdir()
        os.rename(exe, new)
        assert trust.program_state(str(new))[0] == trust.UNCONFIRMED
        assert trust.program_state(exe)[0] == trust.STALE

    def test_a_link_retargeted_is_unconfirmed(self, tmp_path):
        a = _program(tmp_path, "a/tool")
        b = _program(tmp_path, "b/tool", b"other")
        link = tmp_path / "link"
        link.symlink_to(a)
        trust.confirm(str(link))
        link.unlink()
        link.symlink_to(b)
        assert trust.program_state(str(link))[0] == trust.UNCONFIRMED

    def test_revoke_and_reconfirm(self, tmp_path):
        exe = _program(tmp_path, "p/tool")
        trust.confirm(exe)
        trust.revoke(exe)
        assert trust.program_state(exe)[0] == trust.REVOKED
        [row] = trust.list_records()
        assert row["state"] == trust.REVOKED and row["revoked_at"]
        trust.confirm(exe)
        assert trust.program_state(exe)[0] == trust.CONFIRMED

    def test_revoke_without_a_record_is_an_error(self, tmp_path):
        with pytest.raises(trust.TrustError):
            trust.revoke(_program(tmp_path, "p/tool"))

    @pytest.mark.parametrize("bad", ["relative/tool", "/no/such/file"])
    def test_confirm_needs_an_existing_absolute_file(self, bad):
        with pytest.raises(trust.TrustError):
            trust.confirm(bad)

    def test_no_agent_module_can_write_a_record(self):
        """Who may reach the record writers, read from the syntax trees: the settings
        endpoint alone calls `trust.confirm` / `trust.revoke`."""
        root = Path(trust.__file__).resolve().parents[1]
        found = []
        for p in sorted(root.rglob("*.py")):
            rel = p.relative_to(root).as_posix()
            found += trust_writer_violations(p.read_text(encoding="utf-8"), rel)
        assert found == [], found
        assert "trust.confirm" in (root / "api/tools_meta.py").read_text(encoding="utf-8")

    @pytest.mark.parametrize("rel,src", [
        # rule 17: each way to write a record that the checker has to catch, made on purpose
        ("agent/x.py", "from topdown_agent.service import trust\ntrust.confirm('p')\n"),
        ("agent/x.py", "from topdown_agent.service.trust import confirm\n"),
        ("agent/x.py", "from topdown_agent.service.trust import revoke as r, confirm as c\n"),
        ("agent/x.py", "import topdown_agent.service.trust as _t\n_t.confirm('p')\n"),
        ("agent/x.py", "from topdown_agent.service import trust\ngetattr(trust, 'confirm')('p')\n"),
        ("agent/x.py", "from topdown_agent.service import trust\nf = getattr(trust, 'rev' + 'oke')\n"),
        ("agent/x.py", "import importlib\nm = importlib.import_module('topdown_agent.service.trust')\n"),
        ("agent/x.py", "from topdown_agent.service.trust import *\n"),
        ("agent/x.py", "from topdown_agent.service import trust\nT = trust\nT.confirm('p')\n"),
        ("agent/x.py", "from topdown_agent.service import trust\ntrust._revoked_content_save(1, set())\n"),
    ])
    def test_the_writer_check_catches_every_spelling(self, rel, src):
        assert trust_writer_violations(src, rel), (rel, src)

    @pytest.mark.parametrize("rel,src", [
        ("api/tools_meta.py", "from ..service import trust\ntrust.confirm('p')\ntrust.revoke('p')\n"),
        ("agent/x.py", "from topdown_agent.service import trust\ntrust.program_state('p')\n"),
        ("agent/x.py", "class A:\n    def confirm(self): ...\nA().confirm()\n"),
    ])
    def test_the_writer_check_lets_the_allowed_callers_through(self, rel, src):
        assert trust_writer_violations(src, rel) == []

    def test_the_agent_file_tools_are_refused_the_record_directory(self, tmp_path):
        from topdown_agent.agent import permissions
        target = tmp_path / "studio" / ".msryzen/state/registry" / "trust" / "x.json"
        d = permissions.decide("write_file", {"file_path": str(target), "content": "{}"},
                               {}, workspace_root=str(tmp_path / "studio"))
        assert d.behavior == "deny"


# ── 2. discovery ─────────────────────────────────────────────────────────

def _pe(version: tuple[int, int, int, int]) -> bytes:
    ms = (version[0] << 16) | version[1]
    ls = (version[2] << 16) | version[3]
    fixed = struct.pack("<IIII", 0xFEEF04BD, 0x00010000, ms, ls) + b"\0" * 36
    return (b"MZ" + b"\0" * 510 + b"\x34\x03\x34\x00\x00\x00" + "VS_VERSION_INFO".encode("utf-16-le")
            + b"\0\0" + b"\0\0" + fixed + b"\0" * 64)


class TestDiscovery:
    @pytest.fixture
    def no_exec(self, monkeypatch):
        def boom(*a, **k):
            raise AssertionError("discovery started a process")
        for name in ("Popen", "run", "call", "check_output"):
            monkeypatch.setattr(subprocess, name, boom)
        for name in ("system", "posix_spawn", "execv", "startfile"):
            monkeypatch.setattr(os, name, boom, raising=False)

    def test_candidates_carry_their_confirmation_state(self, tmp_path, no_exec):
        exe = _program(tmp_path, "opt/toppic")
        src = tool_discovery.PosixSource()
        src.path_dirs = lambda: [str(Path(exe).parent)]          # type: ignore[method-assign]
        src.common_dirs = lambda: []                              # type: ignore[method-assign]
        assert [c["state"] for c in tool_discovery.candidates(src)] == [trust.UNCONFIRMED]
        trust.confirm(exe)
        assert [c["state"] for c in tool_discovery.candidates(src)] == [trust.CONFIRMED]

    def test_pe_version_is_read_from_bytes(self, tmp_path):
        p = _program(tmp_path, "x.exe", _pe((10, 20, 30, 40)))
        assert tool_discovery.pe_file_version(p) == "10.20.30.40"
        assert tool_discovery.pe_file_version(_program(tmp_path, "y.exe", b"MZ" + b"\0" * 100)) is None
        assert tool_discovery.pe_file_version(_program(tmp_path, "z.exe", b"ELF")) is None

    def test_the_known_list_is_extensible_by_one_line(self, tmp_path, no_exec):
        exe = _program(tmp_path, "d/Newtool.exe")
        src = tool_discovery.PosixSource()
        src.path_dirs = lambda: [str(Path(exe).parent)]          # type: ignore[method-assign]
        src.common_dirs = lambda: []                              # type: ignore[method-assign]
        extra = (*tool_discovery.known_probes(), tool_discovery.ProbeSpec("newtool", "New", ("newtool.exe",), ("new",)))
        assert [c.tool for c in tool_discovery.discover(src, extra)] == ["newtool"]


# ── 5. pack_check: presence is not permission; the bridge is a mode ──────

class TestPackCheck:
    def test_other_launchers_unchanged(self):
        a = pack_check.check_environment(TRUE, "no-such-launcher-xyz")
        assert a.reasons == ("找不到运行它所需的启动器 no-such-launcher-xyz",)
