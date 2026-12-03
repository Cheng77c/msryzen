// HTTP client helpers, shared types and constraint formatting for presets and workflow templates.
// The backend (/api/presets, /api/templates) owns every eligibility rule; nothing here re-checks it.
import type { SettingsPresetsT } from "@/i18n/settings-presets";
import type { ApprovalInterruptValue } from "@/lib/params-review-interrupt";

export type PresetKind = "param_preset" | "workflow_template";
export type PresetScope = "workspace" | "global";

export interface PresetMetric {
  id: string;
  value: number;
  /** null means the metric carries no constraint (shown as the unconstrained marker). */
  constraint: Record<string, unknown> | null;
}

export interface PresetEvidence {
  source: "autosearch" | "workflow_run";
  run_id: string;
  thread_id?: string;
  verified_at?: string;
  validation: "holdout" | "workflow_completed";
  metrics: PresetMetric[];
  heldout_paired?: { gained?: number; lost?: number; p_gain?: number } | null;
}

export interface PresetRow {
  kind: PresetKind;
  id: string;
  scope: PresetScope;
  label: string;
  description?: string;
  enabled: boolean;
  created_at?: string;
  updated_at?: string;
  evidence: PresetEvidence;
  tool_configs?: Record<string, Record<string, unknown>>;
  stale?: boolean;
  stale_reason?: string | null;
}

export class PresetsApiError extends Error {
  status: number;
  code: string | null;

  constructor(status: number, code: string | null, message: string) {
    super(message);
    this.name = "PresetsApiError";
    this.status = status;
    this.code = code;
  }
}

/** Same shape as the backend's PRESET_ID_RE; refuse early rather than round-trip a 400. */
export const PRESET_ID_RE = /^[a-z0-9][a-z0-9._-]{0,63}$/;

const query = (params: Record<string, string | null | undefined>): string => {
  const parts = Object.entries(params)
    .filter(([, v]) => v)
    .map(([k, v]) => `${k}=${encodeURIComponent(String(v))}`);
  return parts.length ? `?${parts.join("&")}` : "";
};

/** `/api/presets/{scope}/{id}` always names its scope in the path. */
export const presetItemUrl = (scope: PresetScope, id: string, threadId: string | null): string =>
  `/api/presets/${encodeURIComponent(scope)}/${encodeURIComponent(id)}${query({ thread_id: threadId })}`;

/** Pull `{code, message}` out of FastAPI's `detail` (string or object). */
export const errorFromBody = (status: number, raw: unknown): PresetsApiError => {
  const fallback = `HTTP ${status}`;
  const hasDetail = Boolean(raw && typeof raw === "object" && (raw as { detail?: unknown }).detail);
  if (status === 403 && !hasDetail) {
    return new PresetsApiError(403, "DEMO_READ_ONLY", "Demo mode is read-only: presets and templates cannot be changed.");
  }
  const detail = raw && typeof raw === "object" ? (raw as { detail?: unknown }).detail : null;
  if (typeof detail === "string") return new PresetsApiError(status, null, detail);
  if (detail && typeof detail === "object") {
    const d = detail as { code?: unknown; message?: unknown };
    return new PresetsApiError(
      status,
      typeof d.code === "string" ? d.code : null,
      typeof d.message === "string" ? d.message : fallback,
    );
  }
  return new PresetsApiError(status, null, fallback);
};

const failure = async (res: Response): Promise<PresetsApiError> => {
  try {
    return errorFromBody(res.status, await res.json());
  } catch {
    return errorFromBody(res.status, null);
  }
};

export const listPresets = async (threadId: string | null): Promise<PresetRow[]> => {
  const res = await fetch(`/api/presets${query({ thread_id: threadId })}`, { cache: "no-store" });
  if (!res.ok) throw await failure(res);
  const data = (await res.json()) as { presets?: PresetRow[] };
  return data.presets ?? [];
};

export const setPresetEnabled = async (
  scope: PresetScope,
  id: string,
  enabled: boolean,
  threadId: string | null,
): Promise<void> => {
  const res = await fetch(presetItemUrl(scope, id, threadId), {
    method: "PATCH",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ enabled }),
  });
  if (!res.ok) throw await failure(res);
};

export const deletePreset = async (scope: PresetScope, id: string, threadId: string | null): Promise<void> => {
  const res = await fetch(presetItemUrl(scope, id, threadId), { method: "DELETE" });
  if (!res.ok) throw await failure(res);
};

export interface IssuePresetInput {
  threadId: string | null;
  runId: string;
  id: string;
  label: string;
  description: string;
  scope: PresetScope;
}

/** Issue a parameter preset from an AutoSearch run; the backend re-verifies the evidence. */
export const issueAutosearchPreset = async (input: IssuePresetInput): Promise<void> => {
  const res = await fetch("/api/presets", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      thread_id: input.threadId ?? "",
      source: "autosearch",
      run_id: input.runId,
      id: input.id,
      label: input.label,
      description: input.description,
      scope: input.scope,
    }),
  });
  if (!res.ok) throw await failure(res);
};

/** `1% FDR, proteoform` for an FDR constraint, `k=v` pairs otherwise; null when unconstrained. */
export const describeConstraint = (
  constraint: Record<string, unknown> | null | undefined,
  t: SettingsPresetsT,
): string | null => {
  if (!constraint || Object.keys(constraint).length === 0) return null;
  const fdr = constraint.fdr;
  if (typeof fdr === "number" && Number.isFinite(fdr)) {
    const pct = Number((fdr * 100).toPrecision(6));
    const level = typeof constraint.level === "string" ? constraint.level : "";
    return level ? t("presets.evidence.fdrLevel", { pct, level }) : t("presets.evidence.fdr", { pct });
  }
  return Object.entries(constraint).map(([k, v]) => `${k}=${String(v)}`).join(", ");
};

/** `workflow_edit.preset_issuance` as the backend previews it (agent/approval.py). */
export interface PresetIssuance {
  id: string;
  scope: "workspace" | "global";
  kind: string;
  label: string;
  description?: string;
  overwrite?: boolean;
  run_id: string;
  validation: "holdout" | "workflow_completed";
  verified_at?: string;
  metrics: (PresetMetric & { constraint_label?: string })[];
  unconstrained?: boolean;
  slots?: { step_id?: string; kind?: string; name?: string }[];
}

/** The issuance preview of an approval interrupt, or null when it is any other card. */
export function presetIssuanceOf(iv: ApprovalInterruptValue): PresetIssuance | null {
  const edit = (iv as { workflow_edit?: { preset_issuance?: PresetIssuance | null } }).workflow_edit;
  const issuance = edit?.preset_issuance;
  return issuance && typeof issuance === "object" ? issuance : null;
}


export const isUserScope = (scope: unknown): scope is PresetScope => scope === "workspace" || scope === "global";

const withQuery = (path: string, params: [string, string | null | undefined][]): string =>
  path + query(Object.fromEntries(params));

/** GET /api/templates, with the conversation so the workspace store is listed too. */
export const templatesListUrl = (threadId: string | null | undefined): string =>
  withQuery("/api/templates", [["thread_id", threadId]]);

/** One template's steps, read from the store named by `scope` (omitted for the built-ins). */
export const readTemplate = async (
  id: string,
  threadId: string | null | undefined,
  scope: unknown,
): Promise<{ steps?: { tool?: string; step_id?: string }[] }> => {
  const url = withQuery(`/api/templates/${encodeURIComponent(id)}`, [
    ["thread_id", threadId],
    ["scope", isUserScope(scope) ? scope : null],
  ]);
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw await failure(res);
  return (await res.json()) as { steps?: { tool?: string; step_id?: string }[] };
};

/** Save the canvas as a template in the chosen store; the backend enforces the evidence gate (422). */
export const saveTemplate = async (id: string, body: Record<string, unknown>): Promise<number> => {
  const res = await fetch(`/api/templates/${encodeURIComponent(id)}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw await failure(res);
  const data = (await res.json().catch(() => ({}))) as { slots?: unknown[] };
  return (data.slots ?? []).length;
};

/** A delete always names its scope: the same id can exist in both stores. */
export const deleteTemplate = async (id: string, scope: unknown, threadId: string | null | undefined): Promise<void> => {
  if (!isUserScope(scope)) {
    throw new PresetsApiError(400, "SCOPE_REQUIRED", "A scope ('workspace' or 'global') is required to delete a template.");
  }
  const url = withQuery(`/api/templates/${encodeURIComponent(id)}`, [["scope", scope], ["thread_id", threadId]]);
  const res = await fetch(url, { method: "DELETE" });
  if (!res.ok) throw await failure(res);
};
