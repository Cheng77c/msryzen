"""Model configuration ``<state_dir>/config/models.yaml``: schema, load-time validation, atomic save."""
from __future__ import annotations

import ipaddress
import socket
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self, get_args
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, PositiveInt, ValidationError, model_validator

from topdown_agent.common.atomic import write_text_atomic
from topdown_agent.models.secrets import (
    ENV_VAR_UNSET_CODE,
    EnvGetter,
    SecretError,
    parse_key_ref,
    resolve_api_key,
)

Role = Literal["main", "aux", "vision"]
Protocol = Literal["anthropic", "openai_compat", "gemini"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]
StatusReason = Literal["ok", "unconfigured", "invalid", "missing_secret"]


@dataclass(frozen=True)
class ModelConfigStatus:
    """Server-side usability evaluation of ``models.yaml`` without network probing."""

    config: ModelsConfig | None
    usable: bool
    status_reason: StatusReason

_ANTHROPIC_EFFORTS = frozenset(get_args(Effort))
_OPENAI_EFFORTS = _ANTHROPIC_EFFORTS
_GEMINI_EFFORTS = frozenset({"low", "medium", "high"})
# Providers whose official LangChain package extracts a reasoning field from replies.
_REASONING_FIELD_PROVIDERS = frozenset({"deepseek"})


@dataclass(frozen=True)
class ConfigErrorDetail:
    """One structured validation failure on ``models.yaml`` without key material."""

    path: str
    reason: str
    code: str | None = None
    env_var: str | None = None


class ModelConfigError(Exception):
    """The model configuration is invalid; ``errors`` lists ``(field path, reason)`` without key material."""

    code = "MODEL_CONFIG_INVALID"

    def __init__(
        self,
        errors: list[tuple[str, str]],
        *,
        details: Sequence[ConfigErrorDetail] | None = None,
    ) -> None:
        self.errors = tuple(errors)
        self.details = (
            tuple(details) if details is not None else tuple(ConfigErrorDetail(path, reason) for path, reason in errors)
        )
        super().__init__(f"[{self.code}] " + "; ".join(f"{path}: {reason}" for path, reason in self.errors))


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Timeouts(_Strict):
    """Seconds; ``connect`` and ``idle`` go to the SDK, ``total`` bounds one logical call in the graph."""

    connect: float
    idle: float
    total: float


class Reasoning(_Strict):
    """Thinking control sent to the provider."""

    effort: Effort | None
    display: Literal["summarized", "omitted"] | None


class Capabilities(_Strict):
    """What the configured model supports; nothing is inferred from the model name."""

    tool_calling: bool
    parallel_tool_calls: bool
    vision: bool
    context_window: PositiveInt
    max_output_tokens: PositiveInt
    reasoning: Literal["none", "adaptive", "effort", "field"]
    reasoning_field: str | None
    strict_tools: bool
    input_examples: bool
    defer_loading: bool
    prompt_cache: Literal["explicit", "implicit", "none"]


class ModelRecord(_Strict):
    """One role's model; every field is required and rules 4-7 plus the ``none`` host rule always apply."""

    protocol: Protocol
    provider: str
    model: str
    base_url: str
    api_key: str
    timeout: Timeouts
    reasoning: Reasoning
    capabilities: Capabilities

    @model_validator(mode="after")
    def _check_rules(self) -> Self:
        problems = record_problems(self)
        if problems:
            raise ValueError("; ".join(problems))
        return self


def _host(url: str) -> str:
    return urlsplit(url).hostname or ""


def _ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def _is_local_host(host: str) -> bool:
    ip = _ip(host)
    return host == "localhost" or (ip is not None and ip.is_loopback)


def _is_private_host(host: str) -> bool:
    ip = _ip(host)
    return _is_local_host(host) or (ip is not None and ip.is_private)


_METADATA_HOSTS = frozenset({
    "metadata",
    "metadata.google.internal",
    "metadata.goog",
    "instance-data",
    "metadata.azure.com",
    "metadata.azure.internal",
    "metadata.aws.internal",
})
_NON_PUBLIC_BLOCKED_NETS = (
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("fd00:ec2::/32"),
    ipaddress.ip_network("fe80::/10"),
)


def _unwrap_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    return ip.ipv4_mapped if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None else ip


def _probe_ip_allowed(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address, *, local_host_allowed: bool
) -> bool:
    addr = _unwrap_ip(ip)
    if addr.is_loopback:
        return local_host_allowed
    if any(addr in net for net in _NON_PUBLIC_BLOCKED_NETS):
        return False
    if addr.is_private or addr.is_link_local or addr.is_reserved or addr.is_multicast or addr.is_unspecified:
        return False
    return addr.is_global


def probe_url_problem(url: str) -> str | None:
    """Return an error reason when a probe URL targets an unsafe or unencrypted host."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return "base_url must be an http or https URL with a host"
    host = parts.hostname.rstrip(".").lower()
    literal = _ip(host)
    is_literal_local = host == "localhost" or (literal is not None and _unwrap_ip(literal).is_loopback)
    if parts.scheme == "http" and not is_literal_local:
        return "base_url must use https unless the host is local"
    if host in _METADATA_HOSTS:
        return "base_url must not target cloud metadata hosts"
    if literal is not None:
        if not _probe_ip_allowed(literal, local_host_allowed=is_literal_local):
            return "base_url must not target private, link-local, metadata, or reserved IP addresses"
        return None
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return None
    for _fam, _kind, _proto, _canon, sockaddr in infos:
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        resolved = _ip(raw_ip)
        if resolved is None or not _probe_ip_allowed(resolved, local_host_allowed=(host == "localhost")):
            return "base_url resolves to a disallowed private, link-local, metadata, or loopback IP"
    return None


def _url_problems(url: str) -> list[str]:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return ["base_url must be an http or https URL with a host"]
    if parts.scheme == "http" and not _is_local_host(parts.hostname):
        return ["base_url must use https unless the host is local"]
    return []


def _key_problems(api_key: str, base_url: str) -> list[str]:
    try:
        key = parse_key_ref(api_key)
    except ValueError as exc:
        return [str(exc)]
    if key.kind == "none" and not _is_private_host(_host(base_url)):
        return ["api_key none is only allowed for local or private-network base_url"]
    return []


def _timeout_problems(t: Timeouts) -> list[str]:
    problems = []
    if not 1 <= t.connect <= 60:
        problems.append("timeout.connect must be within [1, 60]")
    if not 10 <= t.idle <= 600:
        problems.append("timeout.idle must be within [10, 600]")
    if not 60 <= t.total <= 3600:
        problems.append("timeout.total must be within [60, 3600]")
    if t.idle >= t.total:
        problems.append("timeout.idle must be less than timeout.total")
    return problems


def _capability_problems(record: ModelRecord) -> list[str]:
    caps = record.capabilities
    problems = []
    if not caps.tool_calling and caps.parallel_tool_calls:
        problems.append("capabilities.parallel_tool_calls requires tool_calling")
    if record.protocol != "anthropic":
        for name in ("strict_tools", "input_examples", "defer_loading"):
            if getattr(caps, name):
                problems.append(f"capabilities.{name} is only supported by the anthropic protocol")
        if caps.prompt_cache == "explicit":
            problems.append("capabilities.prompt_cache explicit is only supported by the anthropic protocol")
    if record.protocol == "anthropic" and caps.reasoning != "adaptive":
        problems.append("capabilities.reasoning must be adaptive for the anthropic protocol")
    if record.protocol == "openai_compat" and caps.reasoning not in ("none", "effort", "field"):
        problems.append("capabilities.reasoning must be none, effort or field for the openai_compat protocol")
    if record.protocol == "gemini" and caps.reasoning not in ("none", "effort"):
        problems.append("capabilities.reasoning must be none or effort for the gemini protocol")
    if caps.reasoning == "field" and record.provider not in _REASONING_FIELD_PROVIDERS:
        problems.append("capabilities.reasoning field needs a provider with an official package")
    return problems


def _reasoning_problems(record: ModelRecord) -> list[str]:
    effort, display = record.reasoning.effort, record.reasoning.display
    if record.protocol == "anthropic":
        allowed = _ANTHROPIC_EFFORTS
    elif record.protocol in ("openai_compat", "gemini") and record.capabilities.reasoning == "effort":
        allowed = _GEMINI_EFFORTS if record.protocol == "gemini" else _OPENAI_EFFORTS
    else:
        allowed = frozenset({None})
    problems = []
    if effort not in allowed:
        problems.append(f"reasoning.effort must be one of {sorted(map(str, allowed))}")
    if (display is None) == (record.protocol == "anthropic"):
        problems.append("reasoning.display is required for anthropic and must be null otherwise")
    return problems


def record_problems(record: ModelRecord) -> list[str]:
    """Violations of the single-record rules (URL, timeouts, capabilities, effort, key reference shape)."""
    return [
        *_url_problems(record.base_url),
        *_timeout_problems(record.timeout),
        *_capability_problems(record),
        *_reasoning_problems(record),
        *_key_problems(record.api_key, record.base_url),
    ]


class ModelsConfig(_Strict):
    """The whole ``models.yaml`` document; role rules are checked by ``check_config``."""

    version: Literal[1]
    models: dict[Role, ModelRecord]


def config_path(state_dir: Path) -> Path:
    """Location of the single model configuration file."""
    return state_dir / "config" / "models.yaml"


def _validate(data: object) -> ModelsConfig:
    try:
        return ModelsConfig.model_validate(data)
    except ValidationError as exc:
        errors = [(".".join(str(p) for p in err["loc"]) or "<root>", err["msg"]) for err in exc.errors()]
        raise ModelConfigError(errors) from None


def _role_errors(config: ModelsConfig) -> list[tuple[str, str]]:
    errors = [(f"models.{role}", "required role is missing") for role in ("main", "aux") if role not in config.models]
    main, vision = config.models.get("main"), config.models.get("vision")
    if main is not None and not main.capabilities.tool_calling:
        errors.append(("models.main.capabilities.tool_calling", "must be true for the main role"))
    if vision is not None and not vision.capabilities.vision:
        errors.append(("models.vision.capabilities.vision", "must be true for the vision role"))
    return errors


def _key_errors(config: ModelsConfig, state_dir: Path, env_getter: EnvGetter) -> list[ConfigErrorDetail]:
    errors: list[ConfigErrorDetail] = []
    for role, record in config.models.items():
        try:
            resolve_api_key(parse_key_ref(record.api_key), state_dir=state_dir, env_getter=env_getter)
        except SecretError as exc:
            errors.append(
                ConfigErrorDetail(
                    path=f"models.{role}.api_key",
                    reason=str(exc),
                    code=exc.code,
                    env_var=exc.env_var,
                )
            )
    return errors


def check_config(config: ModelsConfig, *, state_dir: Path, env_getter: EnvGetter) -> None:
    """All rules on an already built configuration: single-record rules (re-run, since a config can be
    built without validation), required roles and role capabilities, and key references resolving.

    Raises:
        ModelConfigError: One entry per violation.
    """
    details = [
        ConfigErrorDetail(f"models.{role}", "; ".join(problems))
        for role, record in config.models.items()
        if (problems := record_problems(record))
    ]
    details.extend(ConfigErrorDetail(path, reason) for path, reason in _role_errors(config))
    details.extend(_key_errors(config, state_dir, env_getter))
    if details:
        raise ModelConfigError([(item.path, item.reason) for item in details], details=details)


def unset_env_warnings(config: ModelsConfig | None, *, env_getter: EnvGetter) -> list[ConfigErrorDetail]:
    """Return structured warnings for ``env:<NAME>`` references currently unset in ``env_getter``."""
    if config is None:
        return []
    warnings: list[ConfigErrorDetail] = []
    for role, record in config.models.items():
        ref = parse_key_ref(record.api_key)
        if ref.kind == "env" and ref.name and not env_getter(ref.name):
            warnings.append(
                ConfigErrorDetail(
                    path=f"models.{role}.api_key",
                    reason=f"environment variable {ref.name!r} is not set or empty",
                    code=ENV_VAR_UNSET_CODE,
                    env_var=ref.name,
                )
            )
    return warnings


def validate_for_save(config: ModelsConfig, *, state_dir: Path, env_getter: EnvGetter) -> list[ConfigErrorDetail]:
    """Validate ``config`` for saving: allow unset ``env:<NAME>`` refs as warnings, reject all other errors.

    Raises:
        ModelConfigError: Any record, role, or non-env key rule fails.
    """
    hard_errors = [
        ConfigErrorDetail(f"models.{role}", "; ".join(problems))
        for role, record in config.models.items()
        if (problems := record_problems(record))
    ]
    hard_errors.extend(ConfigErrorDetail(path, reason) for path, reason in _role_errors(config))
    warnings: list[ConfigErrorDetail] = []
    for item in _key_errors(config, state_dir, env_getter):
        if item.code == ENV_VAR_UNSET_CODE:
            warnings.append(item)
        else:
            hard_errors.append(item)
    if hard_errors:
        raise ModelConfigError([(item.path, item.reason) for item in hard_errors], details=hard_errors)
    return warnings


def parse_models_config(text: str, *, state_dir: Path, env_getter: EnvGetter) -> ModelsConfig:
    """Validate a ``models.yaml`` document against all eight load rules.

    Raises:
        ModelConfigError: The document is not YAML or breaks any rule.
    """
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError:
        raise ModelConfigError([("<root>", "not valid YAML")]) from None
    config = _validate(data)
    check_config(config, state_dir=state_dir, env_getter=env_getter)
    return config


def load_models_config(state_dir: Path, *, env_getter: EnvGetter) -> ModelsConfig | None:
    """The validated configuration, or None when the file does not exist (nothing configured yet).

    Raises:
        ModelConfigError: The file exists but is invalid.
    """
    path = config_path(state_dir)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    return parse_models_config(text, state_dir=state_dir, env_getter=env_getter)


def evaluate_models_config(
    config: ModelsConfig | None, *, state_dir: Path, env_getter: EnvGetter
) -> ModelConfigStatus:
    """Classify an already parsed configuration as usable or unusable without probing the network."""
    if config is None:
        return ModelConfigStatus(config=None, usable=False, status_reason="unconfigured")
    structural = [
        (f"models.{role}", "; ".join(problems))
        for role, record in config.models.items()
        if (problems := record_problems(record))
    ]
    if structural or _role_errors(config):
        return ModelConfigStatus(config=config, usable=False, status_reason="invalid")
    if _key_errors(config, state_dir, env_getter):
        return ModelConfigStatus(config=config, usable=False, status_reason="missing_secret")
    return ModelConfigStatus(config=config, usable=True, status_reason="ok")


def inspect_models_config(state_dir: Path, *, env_getter: EnvGetter) -> ModelConfigStatus:
    """Read ``models.yaml`` from ``state_dir`` and return its usability status without raising on bad files."""
    path = config_path(state_dir)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ModelConfigStatus(config=None, usable=False, status_reason="unconfigured")
    except (OSError, UnicodeDecodeError):
        return ModelConfigStatus(config=None, usable=False, status_reason="invalid")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError:
        return ModelConfigStatus(config=None, usable=False, status_reason="invalid")
    try:
        config = _validate(data)
    except ModelConfigError:
        return ModelConfigStatus(config=None, usable=False, status_reason="invalid")
    return evaluate_models_config(config, state_dir=state_dir, env_getter=env_getter)


def referenced_env_vars(state_dir: Path) -> tuple[str, ...]:
    """Return sorted environment variable names referenced as ``env:<NAME>`` in ``models.yaml``."""
    status = inspect_models_config(state_dir, env_getter=lambda _name: None)
    if status.config is None:
        return ()
    names: set[str] = set()
    for record in status.config.models.values():
        ref = parse_key_ref(record.api_key)
        if ref.kind == "env" and ref.name:
            names.add(ref.name)
    return tuple(sorted(names))


def save_models_config(config: ModelsConfig, *, state_dir: Path, env_getter: EnvGetter) -> list[ConfigErrorDetail]:
    """Run ``validate_for_save``, atomically write the file with mode 0600, and return unset-env warnings.

    Raises:
        ModelConfigError: A record, role, or secret-file rule fails; nothing is written.
        topdown_agent.common.atomic.StateFileWriteError: The write failed.
    """
    warnings = validate_for_save(config, state_dir=state_dir, env_getter=env_getter)
    text = yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
    write_text_atomic(config_path(state_dir), text)
    return warnings
