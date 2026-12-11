# Platform Isolation Guidelines (`topdown_agent/platform_layer/`)

## Key File Map (update in same commit when adding/splitting/renaming modules)
- `__init__.py` — `IS_WINDOWS`, `execution_refusal`, `foreign_absolute`, `windows_required_env`, `windows_runtime_dll_dirs`, `with_windows_runtime_path`, `is_elevated_windows_process`, `default_scan_roots`, lazy residual exports
- `file_lock.py` — cross-platform shared/exclusive file and directory locks (`fcntl` on POSIX, `msvcrt` on Windows)
- `fd.py` — no-follow open, directory sync, safe `fchmod`, beneath-root read/write, PTY winsize, Windows delete-share helpers
- `fs.py` — `link_or_copy` (POSIX symlink / Windows 1314 hardlink-copy fallback), `mkdtemp`, FICLONE, `rename_noreplace`
- `process_ops.py` — capability probes, `new_session_kwargs`, `open_pty`, `build_rlimit_applier`, protected PGID kill, `pid_alive`
- `proc.py` / `proc_windows.py` / `supervisor.py` / `residual.py` — unified subprocess spawning, Windows winlaunch handle, Job-object / process-group supervision, residual cleanup
- `sacprobe.py` / `securehome.py` / `winlaunch.py` / `launcher_posix.py` — Windows SAC/LongPaths probes, ACLs, launcher helpers

## Rules
- **OS-module boundary (W8 / D13)**: `platform_layer/` is the ONLY directory under `topdown_agent/` allowed to import `fcntl`, `resource`, `termios`, `pty`, `pwd`, `grp`, `msvcrt`, or `winreg` (enforced by `ruff.toml` `TID251` and `tests/gate/test_platform_boundary_lint.py`).
- **No `os.environ` leaks**: Despite the `TID251` file exemption in `ruff.toml`, `os.environ`/`os.getenv` remains forbidden inside `platform_layer/` except grandfathered sites (enforced by `tests/invariants/test_platform_layer_env.py`).
- **Import safety**: Every module here must import cleanly on Linux and Windows Python 3.12 (`tests/invariants/test_windows_import_safety.py`); keep OS-only stdlib imports lazy inside guarded platform branches.
- **Win32 ctypes safety**: Always declare explicit 64-bit `argtypes`/`restype` (`wintypes.HANDLE`, `c_void_p`, `DWORD`, `BOOL`) and handle `ERROR_ACCESS_DENIED`/`ERROR_PRIVILEGE_NOT_HELD` explicitly.
- **Grandfathered limit**: Do not grow `proc.py` (>800 lines); place new cross-platform helpers in dedicated modules (`fd.py`, `process_ops.py`).
