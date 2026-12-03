"""Startup preflight: aggregate offline config errors, echo effective config,
optionally probe LLM credential liveness, and classify probe failures
(auth → fatal, network/rate-limit → warning). All network/exit side effects
live here; settings.py stays pure.
"""
from __future__ import annotations

import asyncio
import logging
import os
import subprocess as subprocess  # Keep the subprocess patch point for offline preflight tests.
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from pydantic import ValidationError

from topdown_agent.models.config import ModelConfigError, Role, inspect_models_config, load_models_config
from topdown_agent.models.errors import ModelCallError, classify
from topdown_agent.models.factory import activate, get_model, model_record, output_token_cap_kwargs
from topdown_agent.models.secrets import ENV_VAR_UNSET_CODE, EnvGetter, SecretError
from topdown_agent.obs.segment_row import app_version as _app_version

logger = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parents[2]
_FATAL_MODEL_KINDS = frozenset({"authentication", "permission"})


class Level(str, Enum):
    INFO = "INFO"
    WARN = "WARN"
    FATAL = "FATAL"


_LOG_LEVEL = {Level.INFO: logging.INFO, Level.WARN: logging.WARNING, Level.FATAL: logging.ERROR}


@dataclass
class Item:
    level: Level
    domain: str
    message: str
    #: The line's values as separate log fields (LOG_JSON), for readers that must not parse text.
    fields: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreflightReport:
    items: list[Item] = field(default_factory=list)

    def add(self, level: Level, domain: str, message: str, **fields: Any) -> None:
        self.items.append(Item(level, domain, message, fields))

    def has_fatal(self) -> bool:
        return any(i.level is Level.FATAL for i in self.items)

    def render(self) -> str:
        return "\n".join(f"  [{i.level.value}] {i.domain}: {i.message}" for i in self.items)


def _classify(exc: BaseException) -> Level:
    """Classify probe failures: missing secret / auth / permission -> FATAL; transient -> WARN."""
    if isinstance(exc, SecretError):
        return Level.FATAL
    failure = exc if isinstance(exc, ModelCallError) else classify(exc, stream_started=False)
    return Level.FATAL if failure.kind in _FATAL_MODEL_KINDS else Level.WARN


def _llm_line(fields: dict[str, Any]) -> str:
    return f"model={fields['model']} base_url={fields['base_url']} protocol={fields['protocol']}"


def _record_summary(record) -> tuple[dict[str, Any], tuple]:
    fields = {"model": record.model, "base_url": record.base_url, "protocol": record.protocol}
    return fields, (record.protocol, record.model, record.base_url, record.api_key)


def _read_version_marker(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return stripped
    return None


def read_deployment_version(repo: Path, state_dir: Path | None = None) -> str | None:
    """Return a recorded app version or commit from release or state-dir marker files."""
    candidates = [repo / "VERSION", repo / ".app-version"]
    if state_dir is not None:
        candidates.extend([state_dir / "config" / "app-version", state_dir / "app-version"])
    for candidate in candidates:
        value = _read_version_marker(candidate)
        if value:
            return value
    return None


def _read_text_stripped(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except (OSError, UnicodeDecodeError):
        return None


def _resolve_git_dir(dot_git: Path, repo: Path) -> Path | None:
    if dot_git.is_dir():
        return dot_git
    raw_text = _read_text_stripped(dot_git) if dot_git.is_file() else None
    first = raw_text.splitlines()[0].strip() if raw_text else ""
    if not first.startswith("gitdir:"):
        return None
    path = Path(first.split(":", 1)[1].strip())
    return path if path.is_absolute() else (repo / path).resolve()


def _lookup_packed_ref(packed_path: Path, ref: str) -> str | None:
    text = _read_text_stripped(packed_path)
    if not text:
        return None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "^")):
            continue
        parts = stripped.split(None, 1)
        if len(parts) == 2 and parts[1] == ref:
            return parts[0]
    return None


def _git_search_dirs(git_dir: Path) -> list[Path]:
    dirs = [git_dir]
    rel = _read_text_stripped(git_dir / "commondir")
    if rel:
        p = Path(rel)
        dirs.append(p if p.is_absolute() else (git_dir / p).resolve())
    return dirs


def _read_git_head(repo: Path) -> str | None:
    git_dir = _resolve_git_dir(repo / ".git", repo)
    head = _read_text_stripped(git_dir / "HEAD") if git_dir is not None else None
    if not head:
        return None
    if not head.startswith("ref:"):
        return head
    ref = head[4:].strip()
    assert git_dir is not None
    search_dirs = _git_search_dirs(git_dir)
    for d in search_dirs:
        if val := _read_text_stripped(d / ref):
            return val
    for d in search_dirs:
        if sha := _lookup_packed_ref(d / "packed-refs", ref):
            return sha
    return None


def _resolve_app_version(repo: Path, state_dir: Path | None) -> tuple[str | None, str]:
    import topdown_agent

    pkg_ver = getattr(topdown_agent, "__version__", None)
    if pkg_ver:
        return str(pkg_ver), "package"
    git_ver = _app_version(repo) or _read_git_head(repo)
    if git_ver:
        return git_ver, "git"
    file_ver = read_deployment_version(repo, state_dir)
    if file_ver:
        return file_ver, "file"
    return None, "default"


def _echo_deployment(report: PreflightReport, settings: Any) -> None:
    """Deployment variables and the app version, each with where its value came from."""
    from topdown_agent.config.settings import ANOMALY_THRESHOLD_ENV, COMPACTION_ENV, echoed_env

    env = echoed_env()
    parsed: dict[str, Any] = {
        "STUDIO_RECURSION_LIMIT": settings.recursion_limit,
        "STUDIO_SANDBOX_DENY_READ_EXTRA": settings.sandbox_deny_read_extra,
        "STUDIO_SANDBOX_READONLY_EXTRA": settings.sandbox_readonly_extra,
        "STUDIO_SANDBOX_EXEC_PREFIXES": settings.sandbox_exec_prefixes,
        "STUDIO_DESKTOP_PYTHON_BIN": (
            str(settings.desktop_python_bin) if settings.desktop_python_bin is not None else None
        ),
        **{
            env_name: getattr(settings.anomaly, field_name)
            for field_name, env_name in ANOMALY_THRESHOLD_ENV
        },
        **{
            env_name: getattr(settings.compaction, field_name)
            for field_name, env_name in COMPACTION_ENV
        },
    }
    for name, configured_value in env.items():
        source = "env" if configured_value is not None else "default"
        value = parsed.get(name, configured_value)
        level, message = Level.INFO, f"{'<unset>' if value is None else value} (source={source})"
        if name == "VIEWER_TD_PUBLIC_BASE_URL" and env["VIEWER_TD_URL"] and not value:
            level = Level.WARN
            message += "; required when VIEWER_TD_URL is set, viewer links cannot be built"
        report.add(level, name, message, value=value, source=source)
    ver, ver_source = _resolve_app_version(_REPO, getattr(settings, "state_dir", None))
    report.add(
        Level.INFO, "app.version",
        f"{ver} (source={ver_source})" if ver else "unknown (source=default)",
        value=ver or "unknown",
    )
    if not ver:
        report.add(
            Level.INFO,
            "app.version.hint",
            "git metadata unavailable; verify deployed commit or record it in "
            "VERSION or <state_dir>/config/app-version",
        )


def _echo_tools(report: PreflightReport) -> None:
    """Echo effective tool_service.toml, configured [roots], and tool availability."""
    from topdown_agent.service.roots import summarize_environment

    summary = summarize_environment()
    cfg_path, sha, src = summary["config_path"], summary["config_sha12"], summary["config_source"]
    cfg_msg = f"{cfg_path or '<none>'} sha12={sha or '<none>'} (source={src})"
    report.add(Level.INFO, "env.TOOL_SERVICE_CONFIG", cfg_msg, value=cfg_path, sha12=sha, source=src)
    for name, info in summary["roots"].items():
        val, rsrc = info["value"], info["source"]
        report.add(
            Level.INFO, f"tools.root.{name}", f"{val or '<unset>'} (source={rsrc})",
            value=val, source=rsrc,
        )
    report.add(
        Level.INFO, "tools.available", f"{summary['available']}/{summary['total']}",
        available=summary["available"], total=summary["total"],
    )
    for item in summary["unavailable"]:
        report.add(
            Level.INFO, f"tools.unavailable.{item['tool']}", item["reason"],
            tool=item["tool"], reason=item["reason"],
        )


def _probe_profile(profile: Role) -> None:
    """Send a bounded ping through the active model for ``profile``."""
    record = model_record(profile)
    cap_kwargs = output_token_cap_kwargs(record.protocol, 16)
    model = get_model(profile, thinking_off=True).bind(**cap_kwargs)
    asyncio.run(model.ainvoke([HumanMessage(content="ping")]))


def _read_plan_tool(report: PreflightReport) -> tuple[bool, str] | None:
    from topdown_agent.config.settings import plan_tool_setting

    try:
        return plan_tool_setting()
    except (ValueError, OSError) as exc:
        report.add(Level.FATAL, "features.plan_tool", str(exc))
        return None


def _echo_plan_tool(report: PreflightReport, plan_tool: tuple[bool, str] | None) -> None:
    if plan_tool is None:
        return
    enabled, source = plan_tool
    report.add(
        Level.INFO,
        "features.plan_tool",
        f"{str(enabled).lower()} (source={source})",
        value=enabled,
        source=source,
    )


def _redact_text(text: str) -> str:
    """Mask credential and header patterns in text; local import avoids runtime -> config cycle."""
    from topdown_agent.runtime.secret_scan import redact_secrets

    masked, _ = redact_secrets(text)
    return masked


def _summarize_probe_error(exc: BaseException) -> str:
    """Return a short, key-free error summary for preflight and doctor reports."""
    if isinstance(exc, SecretError):
        return "密钥不可用"
    from topdown_agent.models.user_error import friendly_llm_error

    friendly = friendly_llm_error(exc, language="zh")
    if friendly:
        return friendly.rstrip("。")
    raw = f"{type(exc).__name__}: {exc}"
    return " ".join(_redact_text(raw).split())[:200]


def _probe_models(report: PreflightReport, shown: dict[Role, tuple]) -> None:
    seen: set[tuple] = set()
    for profile in ("main", "aux"):
        key = shown.get(profile)
        if key is None or key in seen:
            continue
        seen.add(key)
        model_name = str(key[1])
        try:
            _probe_profile(profile)
            report.add(Level.INFO, f"probe.{profile}", "ok", role=profile, model=model_name)
        except Exception as exc:  # noqa: BLE001 - classify, do not crash startup preflight
            summary = _summarize_probe_error(exc)
            report.add(_classify(exc), f"probe.{profile}", summary, role=profile, model=model_name)


def _read_setting(report: PreflightReport, domain: str, reader, *, prefix_loc: bool = False):
    try:
        return reader()
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(p) for p in err.get("loc", ()))
            full = f"{domain}.{loc}" if (prefix_loc and loc) else domain
            report.add(Level.FATAL, full, err.get("msg", "invalid"))
        return None
    except ValueError as exc:
        report.add(Level.FATAL, domain, str(exc))
        return None


def load_and_activate_models(state_dir: Path, *, env_getter: Any):
    """Load ``<state_dir>/config/models.yaml`` and make it the active configuration.

    Shared by the backend preflight and the AutoSearch subprocess. Returns the
    config, or None when no file exists (every ``get_model`` then raises
    ``not_configured``).

    Raises:
        ModelConfigError: The file exists but is invalid; nothing is activated.
    """
    config = load_models_config(state_dir, env_getter=env_getter)
    activate(config, state_dir=state_dir, env_getter=env_getter)
    return config


def check_models_doctor(state_dir: Path, *, env_getter: EnvGetter) -> PreflightReport:
    """Load model configuration from ``state_dir`` and probe connectivity for ``msryzen doctor``.

    Returns a ``PreflightReport`` with an unconfigured WARN item, FATAL config error items,
    or ``probe.<role>`` items whose error summaries never contain key or header text.
    """
    report = PreflightReport()
    try:
        config = load_and_activate_models(state_dir, env_getter=env_getter)
    except ModelConfigError as exc:
        for path, reason in exc.errors:
            clean = path.strip(".") or "models.config"
            report.add(Level.FATAL, clean, _redact_text(reason))
        return report

    if config is None:
        report.add(Level.WARN, "models.config", "unconfigured", configured=False)
        return report

    shown: dict[Role, tuple] = {}
    for role, record in config.models.items():
        fields, shown[role] = _record_summary(record)
        report.add(Level.INFO, f"llm.{role}", _llm_line(fields), **fields)
    _probe_models(report, shown)
    return report


def _doctor_role_for_domain(domain: str) -> str:
    parts = domain.split(".")
    if len(parts) >= 2 and parts[0] == "models" and parts[1] in ("main", "aux", "vision"):
        return parts[1]
    return "config"


def format_models_doctor(report: PreflightReport) -> list[str]:
    """Format a ``check_models_doctor`` report into the user-facing ``msryzen doctor`` lines."""
    lines: list[str] = []
    for item in report.items:
        if item.domain == "models.config" and item.fields.get("configured") is False:
            lines.append('[WARN] 模型：未配置，请在“设置 → 模型”中完成配置')
        elif item.domain.startswith("probe."):
            role = str(item.fields.get("role") or item.domain.removeprefix("probe."))
            if item.level is Level.INFO and item.message == "ok":
                model_name = str(item.fields.get("model") or "")
                lines.append(f"[OK] 模型 {role}：连通（{model_name}）")
            else:
                summary = _redact_text(item.message)
                lines.append(f"[FAIL] 模型 {role}：连通失败（{summary}），请检查接口地址与密钥")
        elif item.level is Level.FATAL:
            role = _doctor_role_for_domain(item.domain)
            summary = _redact_text(item.message)
            lines.append(f"[FAIL] 模型 {role}：连通失败（{summary}），请检查接口地址与密钥")
    return lines


def _load_models_for_report(
    report: PreflightReport,
    state_dir: Path,
    *,
    env_getter: EnvGetter,
    probe: bool,
) -> tuple[Any, bool]:
    """Load and activate models for preflight, downgrading unset-env errors to WARN when not probing."""
    try:
        return load_and_activate_models(state_dir, env_getter=env_getter), True
    except ModelConfigError as exc:
        env_only = bool(exc.details) and all(d.code == ENV_VAR_UNSET_CODE for d in exc.details)
        if env_only and not probe:
            status = inspect_models_config(state_dir, env_getter=env_getter)
            activate(status.config, state_dir=state_dir, env_getter=env_getter)
            for item in exc.details:
                report.add(Level.WARN, item.path.strip(".") or "models.config", item.reason)
            return status.config, True
        for path, reason in exc.errors:
            clean = path.strip(".") or "models.config"
            report.add(Level.FATAL, clean, reason)
        return None, False


def build_report(*, probe: bool) -> PreflightReport:
    report = PreflightReport()
    from topdown_agent.config import settings as cfg

    plan_tool = _read_plan_tool(report)
    recursion_limit = _read_setting(report, "settings.recursion_limit", cfg.studio_recursion_limit)
    deny_extra = _read_setting(report, "settings.sandbox_deny_read_extra", cfg.studio_sandbox_deny_read_extra)
    readonly_extra = _read_setting(report, "settings.sandbox_readonly_extra", cfg.studio_sandbox_readonly_extra)
    exec_prefixes = _read_setting(report, "settings.sandbox_exec_prefixes", cfg.studio_sandbox_exec_prefixes)
    anomaly = _read_setting(report, "settings.anomaly", cfg.studio_anomaly_thresholds, prefix_loc=True)
    compaction = _read_setting(report, "settings.compaction", cfg.studio_compaction_settings, prefix_loc=True)
    ws_root = cfg.studio_workspace()
    state_dir = cfg.studio_state_dir()
    if any(v is None for v in (
        plan_tool, recursion_limit, deny_extra, readonly_extra, exec_prefixes, anomaly, compaction,
    )):
        return report

    shown: dict[Role, tuple] = {}
    config, ok = _load_models_for_report(report, state_dir, env_getter=cfg.secret_env, probe=probe)
    if not ok:
        return report

    if config is None:
        report.add(Level.INFO, "models.config", "unconfigured (configure models in Settings)", configured=False)
    else:
        report.add(Level.INFO, "models.config", f"roles={','.join(config.models)}", configured=True)
        for role, record in config.models.items():
            fields, shown[role] = _record_summary(record)
            report.add(Level.INFO, f"llm.{role}", _llm_line(fields), **fields)

    snap = cfg.Settings.model_construct(
        workspace=cfg.WorkspaceSettings(root=ws_root),
        state_dir=state_dir,
        recursion_limit=recursion_limit,
        sandbox_deny_read_extra=deny_extra,
        sandbox_readonly_extra=readonly_extra,
        sandbox_exec_prefixes=exec_prefixes,
        desktop_python_bin=cfg.studio_desktop_python_bin(),
        anomaly=anomaly,
        compaction=compaction,
    )
    report.add(Level.INFO, "workspace", f"root={snap.workspace.root}", value=str(snap.workspace.root))
    report.add(Level.INFO, "state", f"dir={snap.state_dir}", value=str(snap.state_dir))
    _echo_deployment(report, snap)
    _echo_plan_tool(report, plan_tool)
    _echo_tools(report)

    if probe and config is not None and os.environ.get("LLM_PREFLIGHT_PROBE", "1") != "0":
        _probe_models(report, shown)

    return report


def run_preflight(*, probe: bool = True) -> None:
    """Log the report, a header record then one record per item, and SystemExit(1) if any FATAL.

    One record per item so that, under LOG_JSON, every line is its own JSON object whose
    ``preflight_key`` and values are fields (the evaluation reads them).
    """
    report = build_report(probe=probe)
    fatal = report.has_fatal()
    logger.log(logging.ERROR if fatal else logging.INFO, "Config preflight %s", "FAILED" if fatal else "OK")
    for item in report.items:
        logger.log(_LOG_LEVEL[item.level], "%s: %s", item.domain, item.message,
                   extra={"preflight_key": item.domain, "preflight_level": item.level.value, **item.fields})
    if fatal:
        raise SystemExit(
            "Config preflight failed — fix the FATAL items above before starting:\n"
            + report.render()
        )
