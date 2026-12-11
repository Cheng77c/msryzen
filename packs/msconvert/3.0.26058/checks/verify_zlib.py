"""L4 check script verifying mzML array compression matches the requested zlib setting."""
from __future__ import annotations

import argparse
import json
import os
import stat
from pathlib import Path
from typing import Any

_ZLIB_ACC = b'accession="MS:1000574"'
_NO_COMPRESSION_ACC = b'accession="MS:1000576"'
_PROBE_BYTES = 4 << 20
_OPEN_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_BINARY", 0)
)


def _few(names: list[str], limit: int = 5) -> str:
    shown = ", ".join(names[:limit])
    return shown + (f" and {len(names) - limit} more" if len(names) > limit else "")


def _read_probe(path: str) -> bytes | None:
    try:
        fd = os.open(path, _OPEN_FLAGS)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return fh.read(_PROBE_BYTES)
    except OSError:
        return None
    finally:
        if fd >= 0:
            os.close(fd)


def _check_compression(ctx: dict[str, Any]) -> dict[str, str]:
    params = ctx.get("params") or {}
    want_zlib = bool(params.get("zlib", True))
    numpress = any(
        params.get(k)
        for k in ("numpress_linear", "numpress_pic", "numpress_slof", "numpress_all")
    )
    wrong: list[str] = []
    for raw_path in ctx.get("output_files") or ():
        if not str(raw_path).lower().endswith(".mzml"):
            continue
        head = _read_probe(str(raw_path))
        if head is None:
            continue
        has_zlib = _ZLIB_ACC in head
        has_uncompressed = _NO_COMPRESSION_ACC in head
        if (not want_zlib and has_zlib) or (
            want_zlib and not numpress and has_uncompressed and not has_zlib
        ):
            wrong.append(Path(str(raw_path)).name)
    if wrong:
        label = "开启" if want_zlib else "关闭"
        return {
            "status": "failed",
            "reason": f"请求的压缩设置与输出不一致（请求 zlib={label}）: {_few(wrong)}",
        }
    return {"status": "passed", "reason": "mzML array compression matches requested zlib setting"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", required=True)
    args = parser.parse_args()
    ctx = json.loads(Path(args.context).read_text(encoding="utf-8"))
    print(json.dumps(_check_compression(ctx), ensure_ascii=False))


if __name__ == "__main__":
    main()
