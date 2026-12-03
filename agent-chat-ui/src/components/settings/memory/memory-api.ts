// HTTP client helpers and shared types for Settings -> Memory.
import type { SettingsMemoryKey } from "@/i18n/settings-memory";

export type MemoryScope = "user" | "workspace";
export type MemoryAuthor = "agent" | "user";

export type EvidenceStatus = "valid" | "missing_run" | "data_changed";

/** A run the memory entry is anchored to (backend `EvidenceRef.to_dict()`). */
export interface EvidenceRef {
  kind: "workflow_node" | "autosearch";
  run_id: string;
  tool?: string | null;
  metric_id?: string | null;
  metric_value?: number | null;
  constraint?: Record<string, unknown> | null;
  input_fingerprint?: string | null;
  captured_at?: string | null;
}

export interface MemoryRow {
  scope: MemoryScope;
  name: string;
  description: string;
  created_at: string;
  updated_at: string;
  written_by: MemoryAuthor;
  source_thread: string | null;
  source_thread_exists: boolean;
  size_bytes: number;
  stale: boolean;
  evidence?: EvidenceRef[];
  evidence_status?: EvidenceStatus;
}

export interface MemoryDetail extends MemoryRow {
  body: string;
}

export interface MemoryKey {
  scope: MemoryScope;
  name: string;
}

export class MemoryApiError extends Error {
  status: number;
  code: string | null;

  constructor(status: number, code: string | null, message: string) {
    super(message);
    this.name = "MemoryApiError";
    this.status = status;
    this.code = code;
  }
}

export const ORIGIN_KEY: Record<MemoryScope, SettingsMemoryKey> = {
  user: "memory.origin.user",
  workspace: "memory.origin.workspace",
};

export const AUTHOR_KEY: Record<MemoryAuthor, SettingsMemoryKey> = {
  agent: "memory.author.agent",
  user: "memory.author.user",
};

const ERROR_CODE_KEY: Record<string, SettingsMemoryKey> = {
  MEMORY_CONFLICT: "memory.error.conflict",
  MEMORY_SENSITIVE: "memory.error.sensitive",
  MEMORY_UNSAFE: "memory.error.unsafe",
  MEMORY_INFRA: "memory.error.infra",
  MEMORY_FULL: "memory.error.full",
  MEMORY_BAD_DESCRIPTION: "memory.error.badDescription",
  MEMORY_EMPTY: "memory.error.empty",
  MEMORY_NOT_FOUND: "memory.error.notFound",
  MEMORY_EXISTS: "memory.error.exists",
  MEMORY_BAD_EVIDENCE: "memory.error.badEvidence",
  MEMORY_BAD_NAME: "memory.error.badName",
  WORKSPACE_NOT_SELECTED: "memory.error.noWorkspace",
  NO_WORKSPACE: "memory.error.noWorkspace",
};

export const EVIDENCE_STATUS_KEY: Record<
  Exclude<EvidenceStatus, "valid">,
  SettingsMemoryKey
> = {
  missing_run: "memory.evidence.missingRun",
  data_changed: "memory.evidence.dataChanged",
};

/** Localised key for a failed create; 409 means the name is taken (not an edit conflict). */
export const createErrorKey = (err: unknown): SettingsMemoryKey => {
  if (err instanceof MemoryApiError) {
    if (err.code && err.code in ERROR_CODE_KEY) return ERROR_CODE_KEY[err.code];
    if (err.status === 409) return "memory.error.exists";
  }
  return "memory.error.createFailed";
};

export const saveErrorKey = (err: unknown): SettingsMemoryKey => {
  if (err instanceof MemoryApiError) {
    if (err.status === 409) return "memory.error.conflict";
    if (err.code && err.code in ERROR_CODE_KEY) {
      return ERROR_CODE_KEY[err.code];
    }
  }
  return "memory.error.saveFailed";
};

const threadQuery = (threadId: string | null): string =>
  threadId ? `?thread_id=${encodeURIComponent(threadId)}` : "";

export const memoryItemUrl = (
  scope: MemoryScope,
  name: string,
  threadId: string | null,
): string => {
  const qs = scope === "workspace" ? threadQuery(threadId) : "";
  return `/api/memory/${encodeURIComponent(scope)}/${encodeURIComponent(name)}${qs}`;
};

const extractDetail = (
  raw: unknown,
  fallbackMessage: string,
): { code: string | null; message: string } => {
  if (!raw || typeof raw !== "object" || !("detail" in raw)) {
    return { code: null, message: fallbackMessage };
  }
  const detail = (raw as { detail: unknown }).detail;
  if (typeof detail === "string") {
    return { code: null, message: detail };
  }
  if (!detail || typeof detail !== "object") {
    return { code: null, message: fallbackMessage };
  }
  const obj = detail as { code?: unknown; message?: unknown };
  return {
    code: typeof obj.code === "string" ? obj.code : null,
    message: typeof obj.message === "string" ? obj.message : fallbackMessage,
  };
};

const parseError = async (res: Response): Promise<MemoryApiError> => {
  const fallback = `HTTP ${res.status}`;
  try {
    const raw: unknown = await res.json();
    const { code, message } = extractDetail(raw, fallback);
    return new MemoryApiError(res.status, code, message);
  } catch {
    return new MemoryApiError(res.status, null, fallback);
  }
};

export const listMemories = async (threadId: string | null): Promise<MemoryRow[]> => {
  const res = await fetch(`/api/memory${threadQuery(threadId)}`, { cache: "no-store" });
  if (!res.ok) throw await parseError(res);
  const data = (await res.json()) as { memories?: MemoryRow[] };
  return data.memories ?? [];
};

export const getMemory = async (
  scope: MemoryScope,
  name: string,
  threadId: string | null,
): Promise<MemoryDetail> => {
  const res = await fetch(memoryItemUrl(scope, name, threadId), { cache: "no-store" });
  if (!res.ok) throw await parseError(res);
  return (await res.json()) as MemoryDetail;
};

export interface UpdateMemoryInput {
  scope: MemoryScope;
  name: string;
  description: string;
  body: string;
  updatedAt: string;
  threadId: string | null;
}

export const updateMemory = async (input: UpdateMemoryInput): Promise<MemoryDetail> => {
  const res = await fetch(memoryItemUrl(input.scope, input.name, input.threadId), {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      description: input.description,
      body: input.body,
      updated_at: input.updatedAt,
    }),
    cache: "no-store",
  });
  if (!res.ok) throw await parseError(res);
  return (await res.json()) as MemoryDetail;
};

export const deleteMemory = async (
  scope: MemoryScope,
  name: string,
  threadId: string | null,
): Promise<void> => {
  const res = await fetch(memoryItemUrl(scope, name, threadId), {
    method: "DELETE",
    cache: "no-store",
  });
  if (!res.ok) throw await parseError(res);
};

export interface CreateMemoryInput {
  name: string;
  description: string;
  body: string;
  evidence: Array<Pick<EvidenceRef, "kind" | "run_id" | "tool">>;
  threadId: string | null;
}

/** Create a workspace memory as the user (scope is never a parameter: S5b writes workspace only). */
export const createMemory = async (input: CreateMemoryInput): Promise<MemoryDetail> => {
  const res = await fetch(memoryItemUrl("workspace", input.name, input.threadId), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      description: input.description,
      body: input.body,
      evidence: input.evidence,
    }),
    cache: "no-store",
  });
  if (!res.ok) throw await parseError(res);
  return (await res.json()) as MemoryDetail;
};
