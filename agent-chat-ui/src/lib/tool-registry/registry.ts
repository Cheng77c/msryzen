// Runtime tool catalogue — what the backend registry says this thread can see
// (`GET /api/tools?thread_id=`) plus each tool's parameter schema
// (`GET /api/tools/{name}`), so a workspace tool pack shows up without a
// frontend rebuild.
//
// Parameter schemas come solely from the registry (`schemaCache`); callers
// surface an explicit loading or error state when the registry is unavailable.

import { resolveBrowserApiBase } from "@/lib/backend-url";
import { reportStartupItem } from "@/lib/startup-marks";

/** Where a tool comes from: built in (the repo's `packs/`), the
 *  current thread's workspace, or one the user registered in settings. */
export type ToolOrigin = "builtin" | "workspace" | "user";

/** What a real run proved about this pack — and whether anyone looked.
 *
 *  A closed discriminated union, mirroring the backend's shape exactly: the
 *  `unassessed` branch structurally cannot carry a verdict, so no caller can
 *  render "we did not look" as "we looked and it was fine". Two adjacent
 *  fields would not survive — the next person merges them back into one.
 *
 *  A list only ever gets `unassessed`: the authoritative answer re-reads every
 *  byte of the pack, which a list would pay per tool. `record_presence` says
 *  whether a record exists, never what it said. `absent` is a determination
 *  ("looked, there is none"); `unknown` is the absence of one ("could not
 *  look") — different facts, different words on screen. */
export type ToolVerification =
  | { kind: "unassessed"; record_presence: "present" | "absent" | "unknown" }
  | {
      kind: "assessed";
      state: "passed" | "failed" | "skipped";
      basis: Record<string, unknown>;
    };

export type RegistryTool = {
  name: string;
  label: string;
  summary: string;
  family: string[];
  version: string;
  origin: ToolOrigin;
  /** Switched off in settings (global). An older backend has no such switch
   *  and omits the field, so absent means enabled — read it via isToolEnabled. */
  enabled?: boolean;
  available: boolean;
  /** Whether the environment check could see the program that actually runs.
   *  An older backend omits the field, so absent means the answer was checked.
   *  `available: false` with `verified: false` is "cannot tell", not "missing"
   *  — the two need different words on screen (D116). */
  verified?: boolean;
  /** Registering and verifying are separate accounts: a pack installs and is
   *  reachable whether or not its example ever ran. An older backend omits the
   *  field — absent means the question was never asked here, which is why the
   *  badge reads it through a guard rather than defaulting either way. */
  verification?: ToolVerification;
  unavailable_reason: string | null;
  /** S13: where the program comes from (bundled / installed / configured / missing /
   *  broken / disabled) and the gate-level state (ok / missing / broken / unverified /
   *  unconfirmed / disabled). An older backend omits both. */
  source?: string;
  state?: string;
  /** G1: the program in use, null for what it does not tell (an older backend, or no
   *  service). `path` is null where no program is in use. `license` only for the three
   *  license-bound tools. */
  supply?: ToolSupply | null;
  /** The path the user pointed this tool at, whether or not it works now; null/absent:
   *  never pointed. A program that was deleted reads as missing with no path in use, so
   *  this is the only sign that a setting is still there to clear. */
  configured_path?: string | null;
  /** A config file that was skipped spoke about this tool: it may run on other settings. */
  config_note?: string;
  multi_parent: string;
  inputs: { role: string; extensions: string[]; required: boolean; multiple: boolean }[];
  outputs: { pattern: string }[];
  // Manifest-v2 typed slots (design §7.4 / §5.1), served only for tools that
  // declare them. Absent — an in-tree spec or a workspace pack that wrote no
  // `inputs`/`outputs` — means type-checked wiring has nothing to go on and
  // the hand-written rule table decides instead.
  declared_inputs?: {
    role: string;
    type: string;
    extensions?: string[];
    required?: boolean;
    multiple?: boolean;
    from?: string;
    as?: string | null;
    stage_as?: string | null;
    reject_types?: string[];
  }[];
  declared_outputs?: { pattern: string; type: string; required?: boolean }[];
};

export type ToolSupply = {
  path: string | null;
  version: string | null;
  version_source: string | null;
  license: {
    required: boolean;
    confirmed: boolean;
    expires: string | null;
    problem: string | null;
  } | null;
};

/** A config file the backend skipped, with what it used instead. */
export type ConfigWarning = {
  file: string;
  message: string;
  fallback: string;
  tools: string[];
  text: string;
};

export type ToolEscapeHatch = {
  param: string;
  style: string;
  program?: string;
};

export type ToolDetail = RegistryTool & {
  params_schema: unknown;
  core_params: string[];
  escape_hatches?: ToolEscapeHatch[];
};

export type PassthroughCheckResult = {
  valid: boolean;
  errors: { field: string; message: string; code: string }[];
  warnings: { field: string; message: string; code: string }[];
};

/** A pack directory the loader refused. `origin` says where it sits, which
 *  is all settings needs: only a user pack can be deleted from there.
 *  `path` is the directory the backend actually found it in — sent back on a
 *  delete so the call names a place, not just a name: a workspace draft and a
 *  registered pack can share a name, and the name alone deleted the wrong one. */
export type InvalidPack = {
  name: string;
  reason: string;
  origin: ToolOrigin;
  path?: string;
};

export type RegistrySnapshot = {
  threadId: string | null;
  rev: string | null;
  tools: RegistryTool[];
  byName: Record<string, RegistryTool>;
  invalid: InvalidPack[];
  /** Why the tool settings file is being ignored, as sentences ([] when it is fine). */
  warnings: string[];
  configWarnings: ConfigWarning[];
  loading: boolean;
  error: string | null;
  /** The HTTP status behind `error`, when the failure was an answer. */
  errorStatus: number | null;
};

// Same addressing as useDagTabStatus: straight to the backend when
// `resolveBrowserApiBase()` names one, else through the Next catch-all proxy —
// which strips one `/api`, hence `/api/api/tools` for the backend's
// `/api/tools`.
const PREFETCH_CONCURRENCY = 6;

export function toolsUrl(path: string, threadId: string | null): string {
  const base = resolveBrowserApiBase() || "/api";
  const q = threadId ? `?thread_id=${encodeURIComponent(threadId)}` : "";
  return `${base}/api/tools${path}${q}`;
}

/** A non-2xx answer from `/api/tools`, with its status: 503 means the backend
 *  service is not ready, which is not the same as "no tools". */
export class ToolRegistryHttpError extends Error {
  constructor(readonly status: number) {
    super(`GET /api/tools → ${status}`);
  }
}

export async function fetchToolRegistry(threadId: string | null): Promise<{
  rev: string;
  tools: RegistryTool[];
  invalid: InvalidPack[];
  warnings?: string[];
  config_warnings?: ConfigWarning[];
}> {
  const r = await fetch(toolsUrl("", threadId), { cache: "no-store" });
  if (!r.ok) throw new ToolRegistryHttpError(r.status);
  return r.json();
}

export async function fetchToolDetail(
  name: string,
  threadId: string | null,
): Promise<ToolDetail> {
  const r = await fetch(toolsUrl(`/${encodeURIComponent(name)}`, threadId), {
    cache: "no-store",
  });
  if (!r.ok) throw new Error(`GET /api/tools/${name} → ${r.status}`);
  return r.json();
}

export async function checkToolPassthrough(
  name: string,
  param: string,
  value: string,
  threadId: string | null,
): Promise<PassthroughCheckResult | null> {
  const base = toolsUrl(`/${encodeURIComponent(name)}/check-passthrough`, threadId);
  const sep = base.includes("?") ? "&" : "?";
  const url = `${base}${sep}param=${encodeURIComponent(param)}&value=${encodeURIComponent(value)}`;
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) return null;
  return (await r.json()) as PassthroughCheckResult;
}

const EMPTY: RegistrySnapshot = {
  threadId: null, rev: null, tools: [], byName: {}, invalid: [],
  warnings: [], configWarnings: [], loading: false, error: null, errorStatus: null,
};

/** Latest snapshot (a live ES binding — importers always see the current
 *  value). */
export let registryCache: RegistrySnapshot = EMPTY;

/** Display label for a tool id in a registry snapshot (case-insensitive fallback). */
export function lookupToolLabelIn(
  snap: Pick<RegistrySnapshot, "byName" | "tools">,
  tool: string,
): string | undefined {
  const direct = snap.byName[tool];
  if (direct) return direct.label || direct.name;
  const lower = tool.toLowerCase();
  const match = snap.tools.find((entry) => entry.name.toLowerCase() === lower);
  return match ? match.label || match.name : undefined;
}

/** Display label for a tool id from `/api/tools` (case-insensitive fallback). */
export function lookupToolLabel(tool: string): string | undefined {
  return lookupToolLabelIn(registryCache, tool);
}
/** `/api/tools/{name}` responses, prefetched after each registry load. */
export const schemaCache = new Map<string, ToolDetail>();
/** Last `/api/tools/{name}` fetch failure per tool, cleared on success or reset. */
export const schemaErrorCache = new Map<string, string>();

const listeners = new Set<() => void>();
let requested: { threadId: string | null } | null = null;
let inflight: Promise<void> | null = null;
let lastNotedRev: string | null = null;
let generation = 0; // bumps on reset / reload so stale responses are dropped

function publish(next: Partial<RegistrySnapshot>): void {
  registryCache = { ...registryCache, ...next };
  listeners.forEach((l) => l());
}

export function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function getSnapshot(): RegistrySnapshot {
  return registryCache;
}

async function prefetchDetails(
  names: string[],
  threadId: string | null,
  gen: number,
): Promise<void> {
  let next = 0;
  const worker = async () => {
    while (next < names.length) {
      const name = names[next++];
      try {
        const detail = await fetchToolDetail(name, threadId);
        if (gen === generation) {
          schemaErrorCache.delete(name);
          schemaCache.set(name, detail);
        }
      } catch (e) {
        if (gen === generation) {
          schemaErrorCache.set(name, e instanceof Error ? e.message : String(e));
        }
      }
    }
  };
  await Promise.all(
    Array.from({ length: Math.min(PREFETCH_CONCURRENCY, names.length) }, worker),
  );
}

/** Load the registry for a thread. Cached per thread; `force` refetches. */
export function loadRegistry(threadId: string | null, force = false): Promise<void> {
  if (!force && requested?.threadId === threadId) return inflight ?? Promise.resolve();
  if (requested?.threadId !== threadId) {
    schemaCache.clear();
    schemaErrorCache.clear();
    registryCache = { ...EMPTY, threadId };
  }
  requested = { threadId };
  const gen = ++generation;
  publish({ threadId, loading: true });
  const p = (async () => {
    try {
      const body = await fetchToolRegistry(threadId);
      if (gen !== generation) return;
      const tools = body.tools ?? [];
      const byName = Object.fromEntries(tools.map((t) => [t.name, t]));
      for (const name of [...schemaCache.keys()]) {
        if (!(name in byName)) schemaCache.delete(name);
      }
      publish({
        rev: body.rev ?? null, tools, byName, invalid: body.invalid ?? [],
        warnings: body.warnings ?? [], configWarnings: body.config_warnings ?? [],
        loading: false, error: null, errorStatus: null,
      });
      void prefetchDetails(tools.map((t) => t.name), threadId, gen);
      reportStartupItem("tools", true);
    } catch (e) {
      if (gen !== generation) return;
      reportStartupItem("tools", false);
      publish({
        loading: false,
        error: e instanceof Error ? e.message : String(e),
        errorStatus: e instanceof ToolRegistryHttpError ? e.status : null,
      });
    } finally {
      if (gen === generation) inflight = null;
    }
  })();
  inflight = p;
  return p;
}

/** Called with the `rev` the status poll returns: a new one means a pack was
 *  added or changed, so reload. Each distinct rev triggers at most one reload. */
export function noteRev(rev: string): void {
  if (!requested || inflight || rev === registryCache.rev || rev === lastNotedRev) return;
  lastNotedRev = rev;
  void loadRegistry(requested.threadId, true);
}

// ── Tool management (settings) ─────────────────────────────────────────────
// Enabling, registering and deleting all change what every thread sees, so
// each success reloads the registry before it resolves: the palette follows
// without a rebuild, and an optimistic switch can drop its override without
// flickering back to the old value.

export const isToolEnabled = (t: Pick<RegistryTool, "enabled">): boolean =>
  t.enabled !== false;

/** `POST /api/tools/packs/inspect` — a read-only check of a local folder.
 *  A folder without a readable manifest has nothing to fill the manifest
 *  fields from, so readers must not count on them. */
export type PackInspectReport = {
  ok: boolean;
  errors: string[];
  name?: string;
  label?: string;
  version?: string;
  summary?: string;
  family?: string[];
  params_count?: number;
  inputs?: { role?: string; type?: string }[];
  outputs?: { pattern?: string; type?: string }[];
  /** `verified` absent means the answer was a checked one (older backend).
   *  `available: false` with `verified: false` is "could not confirm", which
   *  must not be worded as "the program was not found" (D116). */
  availability?: { available: boolean; verified?: boolean; reasons: string[] };
  has_example?: boolean;
  size_bytes?: number;
};

/** `ok` is three-state: true passed, false ran and failed, **null never ran**
 *  (no `example/example.yaml`). The backend has returned null for the skipped
 *  case since D109; this type said `boolean` and was wrong about it before the
 *  three states reached `SmokeResult` itself. Read `ran` to choose wording —
 *  `ok` alone cannot be tested for truthiness without turning a skip into a
 *  failure. */
export type SmokeReport = { ran: boolean; ok: boolean | null; reasons: string[] };

export type RegisterResult =
  | { ok: true; tool: RegistryTool; smoke: SmokeReport }
  | { ok: false; status: number; reasons: string[] };

export const JSON_HEADERS = { "content-type": "application/json" };

type FailureBody = {
  detail?: unknown;
  error?: unknown;
  errors?: unknown;
  smoke?: { reasons?: unknown };
};

/** What a refused management call says, in whichever shape it came:
 *  `{errors}` (400), `{smoke: {reasons}}` (422), or FastAPI's `{detail}`. */
export async function failureReasons(r: Response): Promise<string[]> {
  let body = (await r.json().catch(() => null)) as FailureBody | null;
  // A structured HTTPException detail arrives wrapped one level down.
  if (body?.detail && typeof body.detail === "object" && !Array.isArray(body.detail)) {
    body = body.detail as FailureBody;
  }
  const strings = (v: unknown): string[] =>
    Array.isArray(v)
      ? v.filter((x): x is string => typeof x === "string")
      : typeof v === "string" && v
        ? [v]
        : [];
  const reasons = [
    ...strings(body?.errors),
    ...strings(body?.smoke?.reasons),
    ...strings(body?.detail),
    ...strings(body?.error),
  ];
  return reasons.length > 0 ? reasons : [`HTTP ${r.status}`];
}

async function reloadAfterChange(): Promise<void> {
  if (requested) await loadRegistry(requested.threadId, true);
}

export async function setToolEnabled(name: string, enabled: boolean): Promise<void> {
  const r = await fetch(toolsUrl(`/${encodeURIComponent(name)}/enabled`, null), {
    method: "PUT",
    headers: JSON_HEADERS,
    body: JSON.stringify({ enabled }),
  });
  if (!r.ok) throw new Error((await failureReasons(r)).join("；"));
  await reloadAfterChange();
}

export async function inspectToolPack(path: string): Promise<PackInspectReport> {
  const r = await fetch(toolsUrl("/packs/inspect", null), {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify({ path }),
  });
  if (!r.ok) throw new Error((await failureReasons(r)).join("；"));
  return r.json();
}

/** Refusals (400 checks failed / 409 name taken / 422 example run failed)
 *  come back as a result carrying the backend's reasons, not as a throw. */
export async function registerToolPack(path: string, smoke: boolean): Promise<RegisterResult> {
  const r = await fetch(toolsUrl("/packs", null), {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify({ path, smoke }),
  });
  if (!r.ok) return { ok: false, status: r.status, reasons: await failureReasons(r) };
  const body = (await r.json()) as { tool: RegistryTool; smoke: SmokeReport };
  await reloadAfterChange();
  return { ok: true, tool: body.tool, smoke: body.smoke };
}

/** Delete a pack, naming WHERE the deleted row sits as well as what it is called.
 *
 *  A workspace draft and a registered user pack can carry the same name (that
 *  is precisely why the draft fails to load), so a delete addressed by name
 *  alone is ambiguous and removed the registered pack. `origin` is the row's
 *  own, as `/api/tools` reported it; the backend refuses a workspace row rather
 *  than reaching for the registered pack of that name. An older backend ignores
 *  the parameter, so sending it costs nothing. */
export async function deleteToolPack(
  name: string,
  origin?: ToolOrigin,
): Promise<void> {
  const base = toolsUrl(`/packs/${encodeURIComponent(name)}`, null);
  const r = await fetch(
    origin ? `${base}${base.includes("?") ? "&" : "?"}origin=${origin}` : base,
    { method: "DELETE" },
  );
  if (!r.ok) throw new Error((await failureReasons(r)).join("；"));
  await reloadAfterChange();
}

/** Test helper: forget everything. */
export function resetToolRegistry(): void {
  generation += 1;
  registryCache = EMPTY;
  schemaCache.clear();
  schemaErrorCache.clear();
  requested = null;
  inflight = null;
  lastNotedRev = null;
  listeners.forEach((l) => l());
}
