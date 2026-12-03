"""文件工具在项目文件夹外的读写分层（docs/design/m8-permissions-sandbox.md「2026-10 项目模型与读写分层」）。

项目外默认可读之后，读放行前要先排除两类地方：

* **敏感位置**（:func:`sensitive_reference`）——凭据、密钥、本产品的密钥与状态库。
  读写都拒绝，不给提权入口，各档都适用。判定与 bash 共用
  :func:`bash_rules.credential_reference`（清单在 bash_rules.yaml 的
  ``credential_paths``），这里只补那份静态清单写不出的本产品运行时路径。
* **受限的读**（:func:`restricted_read`）——别的对话的 ``.td_memory``、本产品自己的
  源码树与部署声明要遮的目录（与 bash 沙箱 deny-read 同一份清单）。不是机密，
  仍按旧规则询问，批准后本对话内可读。
"""
from __future__ import annotations

import fnmatch
import os
import re
from collections.abc import Iterable
from pathlib import Path

from topdown_agent.agent import bash_rules

_FOREIGN_MEMORY = ".td_memory"


def _norm(p: Path | str) -> str:
    return os.path.normcase(os.path.abspath(str(p)))


def _within(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:          # 不同盘符
        return False


# 只在项目文件夹外按扩展名认的密钥 / 证书文件。项目里是用户自己的数据，同扩展名的
# 质谱文件不该被误拒；项目外（家目录、别的盘）照拒。bash 不用这几条。
OUTSIDE_KEY_EXTENSIONS: tuple[str, ...] = (
    "*.pem", "*.key", "*.p12", "*.pfx", "*.ppk", "*.kdbx")
# 项目文件夹内只拒这几个精确名字（任何一段路径都比）。
INSIDE_NAMES: tuple[str, ...] = (
    "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*", ".pgpass", ".env*",
    ".git-credentials", ".netrc", "_netrc")
# 原样字符串看起来指向别处（盘符、UNC、`~`、环境变量）：不算项目内，哪怕在
# 这台机器上它会被当成项目里的相对路径解析。
_FOREIGN_LOOKING = re.compile(r"^(?:[A-Za-z]:|[\\/]{2}|~|\$|%)")


def product_secret_paths() -> list[Path]:
    """本产品放密钥与全部对话记录的位置——与 bash 沙箱遮罩同一份来源
    （`service/sandbox.product_secret_paths`）。"""
    from topdown_agent.service import sandbox
    return [Path(p) for p in sandbox.product_secret_paths()]


def _home_claude() -> str | None:
    try:
        return _norm(Path.home().resolve() / ".claude")
    except (OSError, RuntimeError):
        return None


def _credential_hit(text: str, *, workspace_root: str | None) -> str | None:
    """bash 的凭据判定，只是 `.claude` 只认家目录下那一个（那里有登录令牌）。"""
    hit = bash_rules.credential_reference(text, workspace_root=workspace_root)
    if hit is None or hit.lower() != ".claude":
        return hit
    # 去掉 `.claude` 段再比一次：`/srv/x/.claude/.ssh/id_rsa` 里还有别的。
    rest = re.sub(r"(?i)(^|[/\\])\.claude(?=$|[/\\])", r"\1_claude_", text)
    return bash_rules.credential_reference(rest, workspace_root=workspace_root) or hit


def _secret_ancestor_hit(
    raw: str,
    resolved: Path,
    *,
    workspace_root: str | None,
    writable_roots: Iterable[str | Path] = (),
) -> str | None:
    from topdown_agent.service import sandbox, state_dir_guard

    roots = tuple(w for w in writable_roots if w)
    sess = (workspace_root,) if workspace_root else ()
    ancestors = sandbox.state_dir_secret_ancestors(include_lexical=True, writable_roots=roots, session_roots=sess)
    if not ancestors:
        return None
    p = Path(raw)
    candidates = [_norm(resolved)]
    abs_raw = p if (p.is_absolute() or not workspace_root) else Path(workspace_root) / p
    candidates.append(_norm(os.path.abspath(abs_raw)))
    if not p.is_absolute() and workspace_root:
        candidates.append(_norm(os.path.abspath(Path(workspace_root).resolve() / raw)))
    matched = [anc for anc in ancestors if any(_within(cand, _norm(anc)) for cand in candidates)]
    if not matched:
        return None
    for anc in matched:
        if os.path.islink(anc):
            state_dir_guard.warn_if_symlink(anc, context="file_tools")
            break
    return matched[0]


def _product_secret_hit(
    raw: str,
    resolved: Path,
    target: str,
    *,
    workspace_root: str | None,
    writable_roots: Iterable[str | Path] = (),
) -> str | None:
    for secret in product_secret_paths():
        try:
            root = _norm(secret.resolve())
        except (OSError, RuntimeError):
            root = _norm(secret)
        if _within(target, root):
            return str(secret)
    return _secret_ancestor_hit(raw, resolved, workspace_root=workspace_root, writable_roots=writable_roots)


def sensitive_reference(
    raw: str,
    *,
    workspace_root: str | None,
    writable_roots: Iterable[str | Path] = (),
) -> str | None:
    """*raw*（文件工具的一个路径参数）若指向敏感位置，返回命中的那一段；否则 None。

    项目内外按**解析后的真实路径**分（项目里一条指向 ~/.ssh 的链接算项目外）：

    * 项目外：bash 那份凭据清单（原样与真实路径各比一次——认 `~`、`$HOME`、
      反斜杠与盘符、大小写、8.3 短名、`..`、符号链接），外加按扩展名的密钥文件；
      `.claude` 只认家目录下的。
    * 项目内：只认几个精确名字（`INSIDE_NAMES`）。
    * 两边都认本产品的密钥与状态库（没设 STUDIO_DB_PATH 时状态库就在部署工作区里）。
    """
    if not isinstance(raw, str) or not raw:
        return None
    if "\x00" in raw:
        # Fail closed: a path with an embedded NUL cannot name a real file, and Path.resolve() raises
        # ValueError on it. Treat it as a refused reference instead of letting the gate raise.
        return "\x00"
    p = Path(raw)
    if not p.is_absolute() and workspace_root:
        p = Path(workspace_root) / p
    try:
        resolved = p.resolve()
    except (OSError, RuntimeError):
        resolved = p
    target = _norm(resolved)
    if (hit := _product_secret_hit(
            raw, resolved, target, workspace_root=workspace_root, writable_roots=writable_roots)) is not None:
        return hit

    inside = (workspace_root is not None and not _FOREIGN_LOOKING.match(raw)
              and _within(target, _norm(Path(workspace_root).resolve())))
    if inside:
        rel = Path(target).relative_to(_norm(Path(workspace_root).resolve()))
        for seg in rel.parts:
            if any(fnmatch.fnmatch(seg.lower(), pat) for pat in INSIDE_NAMES):
                return seg
        return None

    hits = [h for h in (_credential_hit(raw, workspace_root=workspace_root),
                        _credential_hit(str(resolved).replace("\\", "/"), workspace_root=None))
            if h]
    for hit in hits:
        if hit.lower() != ".claude":
            return hit
    if hits:
        home_claude = _home_claude()
        if home_claude and _within(target, home_claude):
            return hits[0]
    for name in {resolved.name.lower(), re.split(r"[/\\]", raw)[-1].lower()}:
        if any(fnmatch.fnmatch(name, pat) for pat in OUTSIDE_KEY_EXTENSIONS):
            return name
    return None


def restricted_read(resolved: Path, workspace_root: str) -> bool:
    """读 *resolved* 是否仍要先问（批准后本对话内可读）。

    * 别的对话的 ``.td_memory``：线程私有记忆（runtime/memory/path_scope.py），
      本对话自己的那份除外；嵌在本项目文件夹里的别的对话也算。
    * 项目文件夹外、bash 沙箱也遮住的目录：本产品源码树、部署声明的其他检出
      （sandbox.default_deny_read）；技能目录照沙箱的做法放回可读。
    """
    from topdown_agent.service import sandbox

    target = _norm(resolved)
    ws = _norm(Path(workspace_root).resolve())
    if _FOREIGN_MEMORY in Path(target).parts and not _within(
            target, _norm(Path(ws) / _FOREIGN_MEMORY)):
        return True
    if _within(target, ws):
        return False
    if any(_within(target, _norm(r)) for r in sandbox.READ_BACK_UNDER_MASKS):
        return False
    return any(_within(target, _norm(r))
               for r in sandbox._expand_deny_read(sandbox.default_deny_read()))
