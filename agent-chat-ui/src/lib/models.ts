export type RoleName = "main" | "aux" | "vision";
export type Family = "openai" | "anthropic" | "gemini";
export type Protocol = "anthropic" | "openai_compat" | "gemini";
export type Effort = "low" | "medium" | "high" | "xhigh" | "max";
export type ReasoningMode = "none" | "adaptive" | "effort" | "field";
export type PromptCacheMode = "explicit" | "implicit" | "none";
export type ModelStatusReason = "ok" | "unconfigured" | "invalid" | "missing_secret";

export interface CapsSummary {
  tool_call: boolean | null;
  vision: boolean | null;
  reasoning: boolean | null;
  context_window: number | null;
}

export interface MaskedKey {
  kind: "secret" | "env" | "none";
  name: string | null;
  set: boolean;
  last4: string;
}

export interface ModelTimeouts {
  connect: number;
  idle: number;
  total: number;
}

export interface ModelReasoning {
  effort: Effort | null;
  display: "summarized" | "omitted" | null;
}

export interface ModelCapabilities {
  tool_calling: boolean;
  parallel_tool_calls: boolean;
  vision: boolean;
  context_window: number;
  max_output_tokens: number;
  reasoning: ReasoningMode;
  reasoning_field: string | null;
  strict_tools: boolean;
  input_examples: boolean;
  defer_loading: boolean;
  prompt_cache: PromptCacheMode;
}

export interface RoleRecord {
  protocol: Protocol;
  provider: string;
  model: string;
  base_url: string;
  api_key: MaskedKey;
  timeout: ModelTimeouts;
  reasoning: ModelReasoning;
  capabilities: ModelCapabilities;
}

export interface RolePayload {
  protocol: Protocol;
  provider: string;
  model: string;
  base_url: string;
  api_key: string;
  timeout: ModelTimeouts;
  reasoning: ModelReasoning;
  capabilities: ModelCapabilities;
  api_key_value?: string;
}

export interface ModelConfigState {
  version: 1;
  revision: number;
  roles: Partial<Record<RoleName, RoleRecord>>;
  usable: boolean;
  status_reason: ModelStatusReason;
  warnings?: ModelApiErrorItem[];
}

export interface CatalogModel {
  id: string;
  name: string;
  tool_call: boolean | null;
  reasoning: boolean | null;
  vision: boolean;
  context: number | null;
  output?: number | null;
}

export interface Preset {
  id: string;
  name: string;
  family: Family;
  protocol: Protocol;
  provider: string;
  base_url: string;
  needs_key: boolean;
  icon: string;
  timeout: ModelTimeouts;
  models: CatalogModel[];
}

export interface Candidate extends CapsSummary {
  id: string;
  name: string;
  chat: boolean;
  in_catalog: boolean;
}

export interface CheckStep {
  ok?: boolean;
  skipped?: boolean;
  latency_ms?: number;
  error?: string;
  code?: string;
  env_var?: string;
}

export interface CheckResult {
  model?: string;
  status_reason?: ModelStatusReason;
  connection: CheckStep;
  tool_call: CheckStep;
}

export interface RoleDraft {
  presetId: string;
  protocol: Protocol;
  provider: string;
  model: string;
  baseUrl: string;
  keyMode: "secret" | "env" | "none";
  secretName: string;
  envVarName: string;
  apiKeyValue: string;
  editingKey: boolean;
  maskedKey: MaskedKey | null;
  timeout: ModelTimeouts;
  reasoning: ModelReasoning;
  capabilities: ModelCapabilities;
}

export interface ModelApiErrorItem {
  path: string;
  reason: string;
  code?: string;
  env_var?: string;
}

export class ModelsApiError extends Error {
  constructor(
    readonly status: number,
    readonly detail: string,
    readonly errors: ModelApiErrorItem[] = [],
  ) {
    super("Model request failed");
  }
}

const parseApiErrorItems = (raw: unknown): ModelApiErrorItem[] => {
  if (!Array.isArray(raw)) return [];
  const items: ModelApiErrorItem[] = [];
  for (const entry of raw) {
    if (!entry || typeof entry !== "object") continue;
    const obj = entry as Record<string, unknown>;
    if (typeof obj.path !== "string" || typeof obj.reason !== "string") continue;
    const item: ModelApiErrorItem = { path: obj.path, reason: obj.reason };
    if (typeof obj.code === "string") item.code = obj.code;
    if (typeof obj.env_var === "string") item.env_var = obj.env_var;
    items.push(item);
  }
  return items;
};

async function request<T>(
  url: string,
  method: string,
  body?: unknown,
  headers?: Record<string, string>,
): Promise<T> {
  const response = await fetch(url, {
    method,
    cache: "no-store",
    headers: { "Content-Type": "application/json", ...headers },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    let detail = "";
    let errors: ModelApiErrorItem[] = [];
    try {
      const data = await response.json();
      if (typeof data?.detail === "string") detail = data.detail;
      else if (typeof data?.detail?.message === "string") detail = data.detail.message;
      errors = parseApiErrorItems(data?.detail?.errors);
    } catch {
      // Non-JSON response has no structured error detail.
    }
    throw new ModelsApiError(response.status, detail, errors);
  }
  return response.status === 204 ? (undefined as T) : response.json();
}

export const getModelConfig = () => request<ModelConfigState>("/api/model-config", "GET");

export const listPresets = () => request<Preset[]>("/api/model-config/presets", "GET");

export const saveRoleConfig = (role: RoleName, payload: RolePayload, revision: number) =>
  request<ModelConfigState>(
    `/api/model-config/roles/${encodeURIComponent(role)}`,
    "PUT",
    payload,
    { "If-Match": String(revision) },
  );

export const deleteVisionRole = (revision: number) =>
  request<ModelConfigState>("/api/model-config/roles/vision", "DELETE", undefined, {
    "If-Match": String(revision),
  });

export const fetchRemoteModels = (body: {
  protocol: Protocol;
  base_url: string;
  preset?: string;
  api_key?: string;
  api_key_value?: string;
}) => request<{ models: Candidate[] }>("/api/model-config/remote-models", "POST", body);

export const checkRoleConfig = (payload: RolePayload) =>
  request<CheckResult>("/api/model-config/check", "POST", payload);

export function formatContext(tokens: number | null): string {
  if (!tokens) return "";
  return tokens >= 1_000_000
    ? `${+(tokens / 1_000_000).toFixed(1)}M`
    : `${Math.round(tokens / 1000)}K`;
}

export const isLocalUrl = (url: string) => {
  try {
    return ["localhost", "127.0.0.1", "[::1]"].includes(new URL(url).hostname);
  } catch {
    return false;
  }
};

function anthropicCapabilities(catalogModel?: CatalogModel): ModelCapabilities {
  const toolCalling = catalogModel ? (catalogModel.tool_call ?? true) : true;
  const contextWindow = catalogModel?.context ? catalogModel.context : 200_000;
  const maxOutput = Math.min(catalogModel?.output ? catalogModel.output : 32_000, 64_000);
  return {
    tool_calling: toolCalling,
    parallel_tool_calls: toolCalling,
    vision: catalogModel ? catalogModel.vision : true,
    context_window: contextWindow,
    max_output_tokens: maxOutput,
    reasoning: "adaptive",
    reasoning_field: null,
    strict_tools: false,
    input_examples: false,
    defer_loading: false,
    prompt_cache: "explicit",
  };
}

function openaiCompatCapabilities(
  provider: string,
  catalogModel?: CatalogModel,
): ModelCapabilities {
  const isDeepSeek = provider === "deepseek";
  const toolCalling = catalogModel ? (catalogModel.tool_call ?? true) : true;
  let reasoning: ReasoningMode = "none";
  if (isDeepSeek) reasoning = "field";
  else if (catalogModel?.reasoning) reasoning = "effort";
  const contextWindow = catalogModel?.context ? catalogModel.context : 128_000;
  const maxOutput = Math.min(catalogModel?.output ? catalogModel.output : 8192, 32_000);
  return {
    tool_calling: toolCalling,
    parallel_tool_calls: toolCalling,
    vision: catalogModel ? catalogModel.vision : false,
    context_window: contextWindow,
    max_output_tokens: maxOutput,
    reasoning,
    reasoning_field: isDeepSeek ? "reasoning_content" : null,
    strict_tools: false,
    input_examples: false,
    defer_loading: false,
    prompt_cache: "implicit",
  };
}

function geminiCapabilities(catalogModel?: CatalogModel): ModelCapabilities {
  const toolCalling = catalogModel ? (catalogModel.tool_call ?? true) : true;
  const contextWindow = catalogModel?.context ? catalogModel.context : 1_000_000;
  const maxOutput = Math.min(catalogModel?.output ? catalogModel.output : 8192, 64_000);
  return {
    tool_calling: toolCalling,
    parallel_tool_calls: toolCalling,
    vision: catalogModel ? catalogModel.vision : true,
    context_window: contextWindow,
    max_output_tokens: maxOutput,
    reasoning: "none",
    reasoning_field: null,
    strict_tools: false,
    input_examples: false,
    defer_loading: false,
    prompt_cache: "none",
  };
}

export function defaultCapabilitiesFor(
  protocol: Protocol,
  provider: string,
  catalogModel?: CatalogModel,
): ModelCapabilities {
  if (protocol === "anthropic") return anthropicCapabilities(catalogModel);
  if (protocol === "openai_compat") return openaiCompatCapabilities(provider, catalogModel);
  return geminiCapabilities(catalogModel);
}

export function defaultReasoningFor(
  protocol: Protocol,
  capReasoning: ReasoningMode,
  role: RoleName,
): ModelReasoning {
  const defaultEffort: Effort = role === "aux" ? "low" : "medium";
  if (protocol === "anthropic") return { effort: defaultEffort, display: "omitted" };
  if (protocol === "openai_compat" && capReasoning === "effort") {
    return { effort: defaultEffort, display: null };
  }
  return { effort: null, display: null };
}

export function capsToSummary(caps: ModelCapabilities): CapsSummary {
  return {
    tool_call: caps.tool_calling,
    vision: caps.vision,
    reasoning: caps.reasoning !== "none",
    context_window: caps.context_window,
  };
}

function draftFromExisting(
  role: RoleName,
  record: RoleRecord,
  presets: Preset[],
): RoleDraft {
  const matched = presets.find((p) => p.provider === record.provider || p.id === record.provider);
  const keyMode = record.api_key.kind;
  const secretName =
    keyMode === "secret" && record.api_key.name ? record.api_key.name : `${role}-key`;
  const envVarName =
    keyMode === "env" && record.api_key.name ? record.api_key.name : "LLM_API_KEY";
  return {
    presetId: matched ? matched.id : "",
    protocol: record.protocol,
    provider: record.provider,
    model: record.model,
    baseUrl: record.base_url,
    keyMode,
    secretName,
    envVarName,
    apiKeyValue: "",
    editingKey: keyMode === "secret" && !record.api_key.set,
    maskedKey: record.api_key,
    timeout: { ...record.timeout },
    reasoning: { ...record.reasoning },
    capabilities: { ...record.capabilities },
  };
}

function defaultRoleDraft(role: RoleName, presets: Preset[]): RoleDraft {
  const fallback = presets.find((p) => p.id === "anthropic") ?? presets[0];
  const protocol: Protocol = fallback ? fallback.protocol : "anthropic";
  const provider = fallback ? fallback.provider : "anthropic";
  const firstModel = fallback?.models[0];
  const capabilities = defaultCapabilitiesFor(protocol, provider, firstModel);
  if (role === "vision") capabilities.vision = true;
  const keyMode = fallback && !fallback.needs_key ? "none" : "secret";
  const timeout = fallback ? { ...fallback.timeout } : { connect: 10, idle: 240, total: 900 };
  return {
    presetId: fallback ? fallback.id : "",
    protocol,
    provider,
    model: firstModel ? firstModel.id : "",
    baseUrl: fallback ? fallback.base_url : "",
    keyMode,
    secretName: `${role}-key`,
    envVarName: "LLM_API_KEY",
    apiKeyValue: "",
    editingKey: keyMode === "secret",
    maskedKey: null,
    timeout,
    reasoning: defaultReasoningFor(protocol, capabilities.reasoning, role),
    capabilities,
  };
}

export function draftFromRecord(
  role: RoleName,
  record: RoleRecord | undefined,
  presets: Preset[],
): RoleDraft {
  return record ? draftFromExisting(role, record, presets) : defaultRoleDraft(role, presets);
}

export function draftToPayload(draft: RoleDraft): RolePayload {
  let apiKey = "none";
  if (draft.keyMode === "secret") apiKey = `secret:${draft.secretName.trim()}`;
  else if (draft.keyMode === "env") apiKey = `env:${draft.envVarName.trim()}`;
  const payload: RolePayload = {
    protocol: draft.protocol,
    provider: draft.provider.trim() || "custom",
    model: draft.model.trim(),
    base_url: draft.baseUrl.trim(),
    api_key: apiKey,
    timeout: {
      connect: Number(draft.timeout.connect),
      idle: Number(draft.timeout.idle),
      total: Number(draft.timeout.total),
    },
    reasoning: draft.reasoning,
    capabilities: draft.capabilities,
  };
  if (draft.keyMode === "secret" && draft.apiKeyValue.trim()) {
    payload.api_key_value = draft.apiKeyValue.trim();
  }
  return payload;
}
