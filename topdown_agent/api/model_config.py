"""Role-based model configuration API, presets, remote model listing, and live checks."""
from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import anthropic
import httpx
from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator

from topdown_agent.agent.providers import catalog
from topdown_agent.agent.providers.model_fetch import FetchError, fetch_models, normalize_base_url
from topdown_agent.config import settings as app_settings
from topdown_agent.models import factory as model_factory
from topdown_agent.models.config import (
    Capabilities,
    ConfigErrorDetail,
    ModelConfigError,
    ModelConfigStatus,
    ModelRecord,
    ModelsConfig,
    Protocol,
    Reasoning,
    Role,
    Timeouts,
    check_config,
    config_path,
    evaluate_models_config,
    inspect_models_config,
    load_models_config,
    probe_url_problem,
    save_models_config,
    unset_env_warnings,
    validate_for_save,
)
from topdown_agent.models.secrets import (
    ENV_VAR_UNSET_CODE,
    KeyRef,
    SecretError,
    parse_key_ref,
    resolve_api_key,
    write_secret,
)
from topdown_agent.models.user_error import friendly_llm_error

router = APIRouter(prefix="/api/model-config")

_INVALID = "模型配置无效，请检查字段格式。"
_STALE = "配置已被其他页面修改，请刷新后重试。"
_FETCH_FAILED = "无法获取模型列表，请检查服务地址与密钥。"
_CHECK_FAILED = "模型连接检查失败，请检查服务地址、模型标识和密钥配置。"
_UNSET_KEY = "请先填写或配置模型密钥。"
CHECK_TOTAL_TIMEOUT = 60.0

_FAMILY_OF: dict[Protocol, str] = {"openai_compat": "openai", "anthropic": "anthropic", "gemini": "gemini"}
_PROTOCOL_OF: dict[str, Protocol] = {"openai": "openai_compat", "anthropic": "anthropic", "gemini": "gemini"}
_DEFAULT_TIMEOUT_S: dict[Protocol, Timeouts] = {
    "anthropic": Timeouts(connect=10.0, idle=240.0, total=900.0),
    "openai_compat": Timeouts(connect=10.0, idle=383.0, total=900.0),
    "gemini": Timeouts(connect=10.0, idle=600.0, total=900.0),
}
_WRITE_LOCK = threading.Lock()
_fetching: set[tuple[str, str]] = set()


class _RoleInput(ModelRecord):
    api_key_value: SecretStr | None = None


class _RemoteModelsInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    protocol: Protocol
    base_url: str = Field(max_length=2048)
    preset: str = Field(default="", max_length=64)
    api_key: str = Field(default="none", max_length=128)
    api_key_value: SecretStr | None = None

    @field_validator("base_url")
    @classmethod
    def _clean_url(cls, value: str) -> str:
        return _require_clean_url(value) if value else ""


def _require_clean_url(url: str) -> str:
    parts = urlsplit(url)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
    ):
        raise ValueError("base_url must be a clean http or https URL without credentials or query parameters")
    return url.rstrip("/")


def _validation_errors(exc: ValidationError) -> list[dict[str, str]]:
    return [
        {"path": ".".join(str(p) for p in err["loc"]) or "<root>", "reason": err["msg"]}
        for err in exc.errors()
    ]


def _error_item(
    path: str,
    reason: str,
    *,
    code: str | None = None,
    env_var: str | None = None,
) -> dict[str, str]:
    item = {"path": path, "reason": reason}
    if code:
        item["code"] = code
    if env_var:
        item["env_var"] = env_var
    return item


def _detail_items(details: Sequence[ConfigErrorDetail]) -> list[dict[str, str]]:
    return [_error_item(d.path, d.reason, code=d.code, env_var=d.env_var) for d in details]


def _invalid_response(errors: list[dict[str, str]] | None = None) -> HTTPException:
    detail: Any = {"message": _INVALID, "errors": errors} if errors else _INVALID
    return HTTPException(status_code=422, detail=detail)


async def _parse_body(request: Request, schema: type[BaseModel]) -> Any:
    """Validate raw JSON without echoing raw values or secret strings on 422."""
    raw = await request.body()
    if not raw:
        raise _invalid_response()
    try:
        return schema.model_validate_json(raw)
    except ValidationError as exc:
        raise _invalid_response(_validation_errors(exc)) from None
    except ValueError:
        raise _invalid_response() from None


def _mask_key(ref_str: str, state_dir: Path) -> dict[str, Any]:
    ref = parse_key_ref(ref_str)
    if ref.kind == "none":
        return {"kind": "none", "name": None, "set": False, "last4": ""}
    try:
        secret = resolve_api_key(ref, state_dir=state_dir, env_getter=app_settings.secret_env) or ""
    except SecretError:
        return {"kind": ref.kind, "name": ref.name, "set": False, "last4": ""}
    return {"kind": ref.kind, "name": ref.name, "set": True, "last4": secret[-4:] if len(secret) > 4 else ""}


def _public_role(record: ModelRecord, state_dir: Path) -> dict[str, Any]:
    data = record.model_dump(mode="json")
    data["api_key"] = _mask_key(record.api_key, state_dir)
    return data


def _config_response(
    status: ModelConfigStatus,
    state_dir: Path,
    *,
    include_empty_warnings: bool = False,
) -> JSONResponse:
    rev = model_factory.config_revision()
    config = status.config
    roles = {role: _public_role(rec, state_dir) for role, rec in config.models.items()} if config else {}
    warnings = unset_env_warnings(config, env_getter=app_settings.secret_env)
    content: dict[str, Any] = {
        "version": 1,
        "revision": rev,
        "roles": roles,
        "usable": status.usable,
        "status_reason": status.status_reason,
    }
    if warnings or include_empty_warnings:
        content["warnings"] = _detail_items(warnings)
    return JSONResponse(content=content, headers={"ETag": f'"{rev}"'})


def _load_or_500(state_dir: Path) -> ModelsConfig | None:
    status = inspect_models_config(state_dir, env_getter=app_settings.secret_env)
    if status.status_reason == "unconfigured":
        return None
    if status.status_reason != "invalid" and status.config is not None:
        return status.config
    try:
        return load_models_config(state_dir, env_getter=app_settings.secret_env)
    except ModelConfigError as exc:
        path = config_path(state_dir)
        errs = [{"path": p, "reason": r} for p, r in exc.errors]
        raise HTTPException(
            status_code=500,
            detail={"message": f"{path.name}: {exc.errors[0][1]}", "errors": errs},
        ) from None


def _check_if_match(if_match: str | None) -> int:
    rev = model_factory.config_revision()
    token = (if_match or "").strip()
    if token.startswith("W/"):
        token = token[2:].strip()
    if token.strip('"') != str(rev) or not token.strip('"'):
        raise HTTPException(status_code=409, detail=_STALE)
    return rev


def _seed_aux(main: ModelRecord) -> ModelRecord:
    caps_data = main.capabilities.model_dump()
    caps_data["max_output_tokens"] = min(caps_data["max_output_tokens"], 8192)
    caps = Capabilities(**caps_data)
    if main.protocol == "anthropic":
        reasoning = Reasoning(effort="low", display=main.reasoning.display)
    elif main.protocol == "openai_compat" and caps.reasoning == "effort":
        reasoning = Reasoning(effort="low", display=None)
    else:
        reasoning = Reasoning(effort=None, display=None)
    return main.model_copy(update={"capabilities": caps, "reasoning": reasoning})


def _parse_role_record(role_input: _RoleInput) -> ModelRecord:
    try:
        record = ModelRecord.model_validate(role_input.model_dump(exclude={"api_key_value"}))
        _require_clean_url(record.base_url)
        return record
    except ValidationError as exc:
        raise _invalid_response(_validation_errors(exc)) from None
    except ValueError as exc:
        raise _invalid_response([{"path": "base_url", "reason": str(exc)}]) from None


def _extract_secret_override(ref_str: str, key_value: SecretStr | None) -> tuple[KeyRef, str | None]:
    ref = parse_key_ref(ref_str)
    if key_value is None:
        return ref, None
    raw = key_value.get_secret_value().strip()
    if ref.kind != "secret":
        raise _invalid_response([{"path": "api_key_value", "reason": "api_key_value requires secret:<name>"}])
    if not raw:
        raise _invalid_response([{"path": "api_key_value", "reason": "api_key_value must not be empty"}])
    return ref, raw


def _other_key_errors(config: ModelsConfig, skip_role: Role, state_dir: Path) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    for role_name, rec in config.models.items():
        if role_name == skip_role or (skip_role == "main" and role_name == "aux"):
            continue
        try:
            resolve_api_key(parse_key_ref(rec.api_key), state_dir=state_dir, env_getter=app_settings.secret_env)
        except SecretError as exc:
            if exc.code == ENV_VAR_UNSET_CODE:
                continue
            errors.append(_error_item(f"models.{role_name}.api_key", str(exc), code=exc.code, env_var=exc.env_var))
    return errors


def _validate_candidate_before_secret(
    candidate: ModelsConfig, role: Role, *, state_dir: Path, writing_secret: bool
) -> None:
    if not writing_secret:
        try:
            validate_for_save(candidate, state_dir=state_dir, env_getter=app_settings.secret_env)
        except ModelConfigError as exc:
            raise _invalid_response(_detail_items(exc.details)) from None
        return
    # Run structural and non-target checks first so a failing payload leaves secrets untouched.
    try:
        check_config(candidate, state_dir=state_dir, env_getter=lambda _name: "__present__")
    except ModelConfigError as exc:
        skip_paths = {f"models.{role}.api_key"} | ({"models.aux.api_key"} if role == "main" else set())
        non_key = [d for d in exc.details if d.path not in skip_paths]
        if non_key:
            raise _invalid_response(_detail_items(non_key)) from None
    if other_errors := _other_key_errors(candidate, role, state_dir):
        raise _invalid_response(other_errors)


def get_model_config() -> JSONResponse:
    state_dir = app_settings.studio_state_dir()
    status = inspect_models_config(state_dir, env_getter=app_settings.secret_env)
    return _config_response(status, state_dir)


def _apply_role_config(
    role: Role,
    record: ModelRecord,
    key_ref: KeyRef,
    raw_secret: str | None,
    if_match: str | None,
) -> JSONResponse:
    state_dir = app_settings.studio_state_dir()
    with _WRITE_LOCK:
        _check_if_match(if_match)
        current = inspect_models_config(state_dir, env_getter=app_settings.secret_env)
        if current.status_reason == "invalid" and current.config is None:
            _load_or_500(state_dir)
        existing = current.config
        models_map = dict(existing.models) if existing else {}
        models_map[role] = record
        if role == "main" and "aux" not in models_map:
            models_map["aux"] = _seed_aux(record)
        candidate = ModelsConfig.model_construct(version=1, models=models_map)
        _validate_candidate_before_secret(candidate, role, state_dir=state_dir, writing_secret=raw_secret is not None)
        if raw_secret is not None and key_ref.name is not None:
            write_secret(state_dir, key_ref.name, raw_secret)
        try:
            save_models_config(candidate, state_dir=state_dir, env_getter=app_settings.secret_env)
        except ModelConfigError as exc:
            raise _invalid_response(_detail_items(exc.details)) from None
        model_factory.activate(candidate, state_dir=state_dir, env_getter=app_settings.secret_env)
        updated_status = evaluate_models_config(candidate, state_dir=state_dir, env_getter=app_settings.secret_env)
        return _config_response(updated_status, state_dir, include_empty_warnings=True)


async def put_role_config(
    role: Role,
    request: Request,
    if_match: str | None = Header(default=None),
) -> JSONResponse:
    role_input: _RoleInput = await _parse_body(request, _RoleInput)
    record = _parse_role_record(role_input)
    key_ref, raw_secret = _extract_secret_override(record.api_key, role_input.api_key_value)
    return await asyncio.to_thread(_apply_role_config, role, record, key_ref, raw_secret, if_match)


def delete_vision_role(if_match: str | None = Header(default=None)) -> JSONResponse:
    state_dir = app_settings.studio_state_dir()
    with _WRITE_LOCK:
        _check_if_match(if_match)
        existing = _load_or_500(state_dir)
        if existing is None or "vision" not in existing.models:
            raise HTTPException(status_code=404, detail="未配置看图模型。")
        updated = ModelsConfig(version=1, models={k: v for k, v in existing.models.items() if k != "vision"})
        try:
            save_models_config(updated, state_dir=state_dir, env_getter=app_settings.secret_env)
        except ModelConfigError as exc:
            raise _invalid_response(_detail_items(exc.details)) from None
        model_factory.activate(updated, state_dir=state_dir, env_getter=app_settings.secret_env)
        updated_status = evaluate_models_config(updated, state_dir=state_dir, env_getter=app_settings.secret_env)
        return _config_response(updated_status, state_dir)


def list_presets() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for preset in catalog.presets():
        protocol = _PROTOCOL_OF[preset["family"]]
        timeout = _DEFAULT_TIMEOUT_S[protocol].model_dump(mode="json")
        out.append({
            **preset,
            "protocol": protocol,
            "provider": "deepseek" if preset["id"] == "deepseek" else preset["id"],
            "timeout": timeout,
            "recommended": [m["id"] for m in catalog.recommended(preset["id"])],
        })
    return out


def _canonical_url(url: str) -> tuple[str, str, int, str]:
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").rstrip(".").lower()
    port = parts.port or (443 if scheme == "https" else 80)
    return (scheme, host, port, parts.path.rstrip("/"))


def _saved_role_allows_ref(state_dir: Path, base_url: str, ref_str: str) -> bool:
    existing = _load_or_500(state_dir)
    if existing is None:
        return False
    target = _canonical_url(base_url)
    return any(
        rec.api_key == ref_str and _canonical_url(rec.base_url) == target
        for rec in existing.models.values()
    )


def _resolve_transient_key(
    ref_str: str, key_value: SecretStr | None, state_dir: Path, *, base_url: str
) -> str | None:
    try:
        ref, raw = _extract_secret_override(ref_str, key_value)
    except ValueError as exc:
        raise _invalid_response([{"path": "api_key", "reason": str(exc)}]) from None
    if raw is not None:
        return raw
    if ref.kind == "none":
        return None
    if not _saved_role_allows_ref(state_dir, base_url, ref_str):
        raise _invalid_response([{"path": "api_key", "reason": _UNSET_KEY}])
    try:
        return resolve_api_key(ref, state_dir=state_dir, env_getter=app_settings.secret_env)
    except SecretError as exc:
        raise _invalid_response([_error_item("api_key", _UNSET_KEY, code=exc.code, env_var=exc.env_var)]) from None


async def fetch_remote_models(request: Request) -> dict[str, Any]:
    body: _RemoteModelsInput = await _parse_body(request, _RemoteModelsInput)
    family = _FAMILY_OF[body.protocol]
    preset = catalog.preset(body.preset) if body.preset else None
    base_url = body.base_url or (preset["base_url"] if preset else "")
    if not base_url and not preset:
        raise _invalid_response([{"path": "base_url", "reason": "base_url is required when no preset is selected"}])
    if problem := await asyncio.to_thread(probe_url_problem, base_url):
        raise _invalid_response([{"path": "base_url", "reason": problem}])
    state_dir = app_settings.studio_state_dir()
    needs_resolve = body.api_key != "none" or body.api_key_value is not None
    key = (
        await asyncio.to_thread(_resolve_transient_key, body.api_key, body.api_key_value, state_dir, base_url=base_url)
        if needs_resolve
        else ""
    )
    lock_key = (family, normalize_base_url(family, base_url))
    if lock_key in _fetching:
        raise HTTPException(status_code=409, detail="正在获取模型列表，请稍候。")
    _fetching.add(lock_key)
    try:
        models = await fetch_models(family, base_url, key or "", preset=body.preset)
    except FetchError as exc:
        raise HTTPException(status_code=502, detail=friendly_llm_error(exc) or _FETCH_FAILED) from None
    finally:
        _fetching.discard(lock_key)
    return {"models": models}


@tool
def record_number(value: int) -> str:
    """Record a number. Has no side effects."""
    return "recorded"


async def _timed(coro: Any, deadline: float, *, tools_unknown: bool = False) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        result = await asyncio.wait_for(coro, timeout=max(deadline - start, 0.01))
    except Exception as exc:  # noqa: BLE001 - sanitize upstream error before returning to UI
        return {"ok": False, "error": friendly_llm_error(exc, tools_unknown=tools_unknown) or _CHECK_FAILED}
    ms = round((time.perf_counter() - start) * 1000)
    return {"ok": True, "latency_ms": ms} if result else {
        "ok": False,
        "latency_ms": ms,
        "error": "模型未按工具调用往返返回结果。",
    }


async def _close_clients(clients: Sequence[httpx.AsyncClient | None]) -> None:
    for client in clients:
        if isinstance(client, httpx.AsyncClient):
            await client.aclose()


def _build_probe_runnable(
    record: ModelRecord,
    *,
    api_key: str | None,
    tools: Sequence[dict[str, Any] | BaseTool] | None = None,
) -> tuple[Runnable, httpx.AsyncClient | None]:
    instance = model_factory.build_model(record, api_key=api_key, thinking_off=True)
    if isinstance(instance, ChatAnthropic):
        # Transient check probes attach an explicit redirect-free HTTP client per L10 §2.1 E3.
        probe_http = httpx.AsyncClient(
            timeout=model_factory.http_timeout(record),
            follow_redirects=False,
            trust_env=True,
        )
        instance.__dict__["_async_client"] = anthropic.AsyncAnthropic(
            **instance._client_params,
            http_client=probe_http,
        )
    else:
        probe_http = getattr(instance, "http_async_client", None)
    bound: Runnable = instance
    if tools is not None:
        bound = instance.bind_tools(tools, **model_factory.tool_bind_options(record))
    return model_factory.bind_request_timeout(bound, record), probe_http


def _resolve_check_key(
    ref_str: str, key_value: SecretStr | None, state_dir: Path, *, base_url: str
) -> tuple[str | None, SecretError | None]:
    try:
        ref, raw = _extract_secret_override(ref_str, key_value)
    except ValueError as exc:
        raise _invalid_response([{"path": "api_key", "reason": str(exc)}]) from None
    if raw is not None:
        return raw, None
    if ref.kind == "none":
        return None, None
    if not _saved_role_allows_ref(state_dir, base_url, ref_str):
        raise _invalid_response([{"path": "api_key", "reason": _UNSET_KEY}])
    try:
        return resolve_api_key(ref, state_dir=state_dir, env_getter=app_settings.secret_env), None
    except SecretError as exc:
        if exc.code == ENV_VAR_UNSET_CODE:
            return None, exc
        raise _invalid_response([_error_item("api_key", _UNSET_KEY, code=exc.code, env_var=exc.env_var)]) from None


def _missing_env_check_result(model_name: str, exc: SecretError) -> dict[str, Any]:
    return {
        "model": model_name,
        "status_reason": "missing_secret",
        "connection": {"ok": False, "code": exc.code, "env_var": exc.env_var, "error": _UNSET_KEY},
        "tool_call": {"skipped": True},
    }


async def check_model_config(request: Request) -> dict[str, Any]:
    role_input: _RoleInput = await _parse_body(request, _RoleInput)
    record = _parse_role_record(role_input)
    if problem := await asyncio.to_thread(probe_url_problem, record.base_url):
        raise _invalid_response([{"path": "base_url", "reason": problem}])
    state_dir = app_settings.studio_state_dir()
    resolved_key, missing_env = await asyncio.to_thread(
        _resolve_check_key, record.api_key, role_input.api_key_value, state_dir, base_url=record.base_url
    )
    if missing_env is not None:
        return _missing_env_check_result(record.model, missing_env)
    cap_kwargs = model_factory.output_token_cap_kwargs(record.protocol, min(256, record.capabilities.max_output_tokens))
    probe_clients: list[httpx.AsyncClient | None] = []
    llm_tools: Runnable | None = None
    try:
        llm_chat, chat_http = await asyncio.to_thread(
            _build_probe_runnable, record, api_key=resolved_key
        )
        probe_clients.append(chat_http)
        if record.capabilities.tool_calling:
            llm_tools, tools_http = await asyncio.to_thread(
                _build_probe_runnable, record, api_key=resolved_key, tools=[record_number]
            )
            probe_clients.append(tools_http)

        async def chat_step() -> bool:
            await llm_chat.ainvoke([("human", "Reply OK.")], **cap_kwargs)
            return True

        async def tools_step() -> bool:
            assert llm_tools is not None
            history: list[Any] = [HumanMessage(content="Call the record_number tool with value 7, then say done.")]
            reply = await llm_tools.ainvoke(history, **cap_kwargs)
            if not getattr(reply, "tool_calls", None):
                return False
            history += [
                reply,
                *(ToolMessage(content=record_number.invoke(c["args"]), tool_call_id=c["id"]) for c in reply.tool_calls),
            ]
            final = await llm_tools.ainvoke(history, **cap_kwargs)
            return bool(final.content) and not final.tool_calls

        deadline = time.perf_counter() + CHECK_TOTAL_TIMEOUT
        connection = await _timed(chat_step(), deadline)
        tool_call: dict[str, Any]
        if not connection["ok"] or not record.capabilities.tool_calling:
            tool_call = {"skipped": True}
        else:
            tool_call = await _timed(tools_step(), deadline, tools_unknown=True)
        return {"model": record.model, "connection": connection, "tool_call": tool_call}
    finally:
        await _close_clients(probe_clients)


router.add_api_route("", get_model_config, methods=["GET"])
router.add_api_route("/roles/{role}", put_role_config, methods=["PUT"])
router.add_api_route("/roles/vision", delete_vision_role, methods=["DELETE"])
router.add_api_route("/presets", list_presets, methods=["GET"])
router.add_api_route("/remote-models", fetch_remote_models, methods=["POST"])
router.add_api_route("/check", check_model_config, methods=["POST"])
