// The decision a run waits for when only some samples failed (P3-D2; backend: P3-A4).
//
//   GET  /dag/runs/{job_group_id}/decision  what failed, what may be done, the log
//   POST /dag/runs/{job_group_id}/decision  retry_failed | exclude_and_continue
//
// Pure helpers and the three requests. The component keeps no rule of its own: the
// backend decides what is allowed, this file only words what it said.

import { resolveBrowserApiBase } from "@/lib/backend-url";
import type { GraphDocV3, GraphPanel } from "@/lib/graph-doc";

/** One request's total time; nothing waits on the backend for longer. */
export const DECISION_TIMEOUT_MS = 20_000;

export type DecisionFailure = {
  step_id: string;
  sample_key: string | null;
  error_code: string | null;
  error_message: string | null;
};

export type DecisionFailedCheck = {
  step_id?: string;
  sample_key?: string | null;
  id?: string;
  type?: string;
  reason?: string;
  verify_json?: string;
};

export type DecisionOffer = {
  kind?: string;
  step_id?: string;
  failed_checks?: DecisionFailedCheck[];
  failed: DecisionFailure[];
  skipped_steps: string[];
  options: string[];
};

export type DecisionHistoryRow = {
  kind: string;
  pass: number;
  action: string | null;
  detail?: { failed?: { step_id: string; sample_key: string | null }[] } | null;
};

export type DecisionView = {
  state: string;
  pass: number;
  offered: DecisionOffer | null;
  history: DecisionHistoryRow[];
  /** The manifest version the run was made from; null when the backend does not say. */
  samples: ManifestRef | null;
};

export type DecisionAction = "retry_failed" | "exclude_and_continue" | "accept_and_continue";

const base = () => resolveBrowserApiBase() || "/api";
const urlOf = (group: string) => `${base()}/dag/runs/${encodeURIComponent(group)}/decision`;

const str = (v: unknown): string | null => (typeof v === "string" && v !== "" ? v : null);

const parseFailedCheck = (c: Record<string, unknown>): DecisionFailedCheck => {
  const stepId = str(c.step_id);
  const id = str(c.id);
  const type = str(c.type);
  const reason = str(c.reason);
  const verifyJson = str(c.verify_json);
  return {
    ...(stepId ? { step_id: stepId } : {}),
    ...(c.sample_key !== undefined ? { sample_key: str(c.sample_key) } : {}),
    ...(id ? { id } : {}),
    ...(type ? { type } : {}),
    ...(reason ? { reason } : {}),
    ...(verifyJson ? { verify_json: verifyJson } : {}),
  };
};

const parseOffered = (o: unknown): DecisionOffer | null => {
  if (!o || typeof o !== "object") return null;
  const obj = o as Record<string, unknown>;
  const kind = str(obj.kind);
  const stepId = str(obj.step_id);
  const checks = Array.isArray(obj.failed_checks)
    ? obj.failed_checks
        .filter((c): c is Record<string, unknown> => !!c && typeof c === "object")
        .map(parseFailedCheck)
    : null;
  return {
    ...(kind ? { kind } : {}),
    ...(stepId ? { step_id: stepId } : {}),
    ...(checks ? { failed_checks: checks } : {}),
    failed: (Array.isArray(obj.failed) ? obj.failed : [])
      .filter((f): f is Record<string, unknown> => !!f && typeof f === "object")
      .map((f) => ({
        step_id: str(f.step_id) ?? "",
        sample_key: str(f.sample_key),
        error_code: str(f.error_code),
        error_message: str(f.error_message),
      })),
    skipped_steps: (Array.isArray(obj.skipped_steps) ? obj.skipped_steps : []).filter(
      (s): s is string => typeof s === "string",
    ),
    options: (Array.isArray(obj.options) ? obj.options : []).filter((s): s is string => typeof s === "string"),
  };
};

/** The answer of GET, or null when it cannot be read (a failed read is not "nothing to decide"). */
export async function fetchDecision(group: string): Promise<DecisionView | null> {
  try {
    const r = await fetch(urlOf(group), { cache: "no-store", signal: AbortSignal.timeout(DECISION_TIMEOUT_MS) });
    if (!r.ok) return null;
    const b = (await r.json()) as Record<string, unknown>;
    const offered = parseOffered(b.offered);
    return {
      state: String(b.state ?? ""),
      pass: typeof b.pass === "number" ? b.pass : 1,
      offered,
      history: Array.isArray(b.history) ? (b.history as DecisionHistoryRow[]) : [],
      samples:
        b.samples && typeof b.samples === "object" &&
        typeof (b.samples as ManifestRef).manifest_id === "string" &&
        typeof (b.samples as ManifestRef).version === "number"
          ? { manifest_id: (b.samples as ManifestRef).manifest_id, version: (b.samples as ManifestRef).version }
          : null,
    };
  } catch {
    return null;
  }
}

export type DecisionPostResult =
  | { ok: true; pass: number }
  | { ok: false; code: string; status: number };

/** Send the decision. `expectPass` is the pass the screen read, so a decision made elsewhere
 *  in between is refused (409 DECISION_ALREADY_TAKEN) instead of applied twice. */
type PostDecisionOptions = { exclude?: readonly string[]; reason?: string };

export async function postDecision(
  group: string,
  action: DecisionAction,
  expectPass: number,
  options?: readonly string[] | PostDecisionOptions,
): Promise<DecisionPostResult> {
  const opts: PostDecisionOptions = Array.isArray(options)
    ? { exclude: options }
    : (options as PostDecisionOptions | undefined) ?? {};
  const exclude = opts.exclude;
  const reason = opts.reason;
  try {
    const r = await fetch(urlOf(group), {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        action,
        expect_pass: expectPass,
        ...(exclude ? { exclude } : {}),
        actor: "user",
        ...(reason ? { reason } : {}),
      }),
      signal: AbortSignal.timeout(DECISION_TIMEOUT_MS),
    });
    const b = (await r.json().catch(() => ({}))) as { pass?: number; detail?: { code?: string } | string };
    if (r.ok) return { ok: true, pass: typeof b.pass === "number" ? b.pass : expectPass + 1 };
    const code = typeof b.detail === "object" && b.detail?.code ? b.detail.code : "FAILED";
    return { ok: false, code, status: r.status };
  } catch {
    return { ok: false, code: "NETWORK", status: 0 };
  }
}

/** The samples that failed, once each, in the order they were first named. */
export function failedSamples(offer: DecisionOffer | null): string[] {
  const seen = new Set<string>();
  for (const f of offer?.failed ?? []) if (f.sample_key) seen.add(f.sample_key);
  return [...seen];
}

const shardKey = (step: string, sample: string | null) => `${step}\u0000${sample ?? ""}`;

/** How many passes a shard failed in: one per offer that names it. The current offer is among
 *  the rows; one that is not (the log has not caught up) still counts once. */
export function failureCounts(offer: DecisionOffer | null, history: readonly DecisionHistoryRow[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const row of history) {
    if (row.kind !== "offered") continue;
    for (const f of row.detail?.failed ?? []) {
      const k = shardKey(f.step_id, f.sample_key);
      counts.set(k, (counts.get(k) ?? 0) + 1);
    }
  }
  for (const f of offer?.failed ?? []) {
    const k = shardKey(f.step_id, f.sample_key);
    if (!counts.has(k)) counts.set(k, 1);
  }
  return counts;
}

export const failureCountOf = (counts: ReadonlyMap<string, number>, f: DecisionFailure): number =>
  counts.get(shardKey(f.step_id, f.sample_key)) ?? 1;

export type ManifestRef = { manifest_id: string; version: number };

/** What the screen asks of the graph for an exclusion (P5): the local graph is changed through the
 *  one save channel (use-graph-doc-sync), never by a write of its own. */
export type GraphExcludeOutcome = "queued" | "noSamples" | "changed";

/** The tab's exclusion list with `samples` added, or why not: the tab no longer refers to the
 *  manifest version the run was made from (`changed`, also when the run's version is not known),
 *  or to no manifest at all (`noSamples`). Pure; the caller hands the result to the save channel. */
export function withExcluded(
  samples: { manifest_id?: string; version?: number; excluded?: string[] } | null | undefined,
  run: ManifestRef | null,
  add: readonly string[],
): { ok: true; samples: Record<string, unknown> } | { ok: false; outcome: "noSamples" | "changed" } {
  if (!samples || typeof samples !== "object") return { ok: false, outcome: "noSamples" };
  if (!run || samples.manifest_id !== run.manifest_id || samples.version !== run.version) {
    return { ok: false, outcome: "changed" };
  }
  const have = new Set((samples.excluded ?? []).map((k) => k.toLowerCase()));
  return {
    ok: true,
    samples: { ...samples, excluded: [...(samples.excluded ?? []), ...add.filter((k) => !have.has(k.toLowerCase()))] },
  };
}

export type StoredOutcome = "ok" | "changed" | "failed";

/** `p`, or `fallback` once `ms` is up: no wait in this file is longer than its budget, whatever the
 *  requests under it do (a request that hangs is abandoned, not waited for). */
export async function withDeadline<T>(p: Promise<T>, ms: number, fallback: T): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      p,
      new Promise<T>((resolve) => {
        timer = setTimeout(() => resolve(fallback), ms);
      }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

/** One tab's saved manifest reference and exclusion list, read from the server. `null`: the tab
 *  or its reference is not there; `"unreadable"`: the read failed, hung (`timeoutMs`) or was damaged. */
export async function readStoredSamples(
  threadId: string,
  tabId: string,
  panel: GraphPanel,
  timeoutMs = 8_000,
): Promise<{ manifest_id?: string; version?: number; excluded?: string[] } | null | "unreadable"> {
  try {
    const r = await fetch(`${base()}/graph-docs?thread_id=${encodeURIComponent(threadId)}`, {
      cache: "no-store",
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (!r.ok) return "unreadable";
    const b = (await r.json()) as { doc?: GraphDocV3 | null };
    if (!b.doc || !Array.isArray(b.doc.tabs)) return "unreadable";
    const tab = b.doc.tabs.find((t) => t.tab_id === tabId && t.panel === panel) as
      | { samples?: { manifest_id?: string; version?: number; excluded?: string[] } }
      | undefined;
    return tab?.samples && typeof tab.samples === "object" ? tab.samples : null;
  } catch {
    return "unreadable";
  }
}

export const sameManifest = (
  ref: { manifest_id?: string; version?: number } | null | undefined,
  run: ManifestRef,
): boolean => !!ref && ref.manifest_id === run.manifest_id && ref.version === run.version;

/** Read-only: did the save channel get the exclusion into the stored graph? Asks until it has, the
 *  tab turns out to refer to another manifest version, or `budgetMs` is up (then "failed", also when
 *  a request hangs). Never throws. */
export function verifyExcludedStored(
  threadId: string,
  tabId: string,
  panel: GraphPanel,
  samples: readonly string[],
  run: ManifestRef,
  budgetMs = 20_000,
  everyMs = 600,
  /** Aborted once the answer is no longer wanted: the polling stops (the result is then not used). */
  stop?: AbortSignal,
): Promise<StoredOutcome> {
  const end = Date.now() + budgetMs;
  const loop = async (): Promise<StoredOutcome> => {
    for (;;) {
      const left = end - Date.now();
      if (left <= 0 || stop?.aborted) return "failed";
      const ref = await readStoredSamples(threadId, tabId, panel, Math.min(8_000, left));
      if (ref && ref !== "unreadable") {
        if (!sameManifest(ref, run)) return "changed";
        const got = new Set((ref.excluded ?? []).map((k) => k.toLowerCase()));
        if (samples.every((k) => got.has(k.toLowerCase()))) return "ok";
      }
      await new Promise((r) => setTimeout(r, everyMs));
    }
  };
  return withDeadline(loop(), budgetMs, "failed" as StoredOutcome);
}

/** Has the decision this screen sent (same pass, same action) landed on the backend, whatever became
 *  of the answer to it? Asked a few times within `budgetMs`: the answer may have been lost while the
 *  write was done. */
export function decisionLanded(
  group: string,
  pass: number,
  action: DecisionAction,
  tries = 4,
  everyMs = 800,
  budgetMs = 20_000,
): Promise<boolean> {
  const loop = async (): Promise<boolean> => {
    for (let i = 0; i < tries; i += 1) {
      const v = await fetchDecision(group);
      if (v && v.history.some((h) => h.kind === "decided" && h.pass === pass && h.action === action)) return true;
      if (i < tries - 1) await new Promise((r) => setTimeout(r, everyMs));
    }
    return false;
  };
  return withDeadline(loop(), budgetMs, false);
}

export type ExcludeDeps = {
  threadId: string;
  tabId: string;
  panel: GraphPanel;
  /** Change the local graph (queues the save). `dropped` settles when the save channel drops the queued
   *  exclusion because the stored tab no longer refers to the run's manifest. */
  exclude: (
    tabId: string,
    samples: string[],
    run: ManifestRef | null,
  ) => { outcome: GraphExcludeOutcome; dropped?: Promise<"changed" | "givenUp" | void> } | Promise<{ outcome: GraphExcludeOutcome; dropped?: Promise<"changed" | "givenUp" | void> }>;
  budgetMs?: number;
};

export type ExcludeResult = "ok" | "noSamples" | "changed" | "failed" | "busy";

const inFlight = new Set<string>();

/** The graph's exclusion (P5), the whole of it: the saved tab is asked first and must still refer to
 *  the manifest version the run was made from; then the local graph is changed (the one save channel);
 *  then the stored graph is read back. A manifest found changed after queueing is shown as changed:
 *  the save channel drops the queued exclusion by itself (it is conditional on the manifest).
 *  One at a time per tab and sample set. Never throws. */
export async function runGraphExclusion(deps: ExcludeDeps, samples: string[], run: ManifestRef | null): Promise<ExcludeResult> {
  const key = `${deps.threadId}|${deps.tabId}|${[...samples].sort().join(",")}`;
  if (inFlight.has(key)) return "busy";
  inFlight.add(key);
  try {
    if (!run) return "changed";
    const stored = await readStoredSamples(deps.threadId, deps.tabId, deps.panel, Math.min(8_000, deps.budgetMs ?? 8_000));
    if (stored === "unreadable") return "failed";
    if (stored === null) return "noSamples";
    if (!sameManifest(stored, run)) return "changed";
    const q = await withDeadline(Promise.resolve(deps.exclude(deps.tabId, samples, run)), deps.budgetMs ?? 8_000, null);
    if (!q) return "failed";
    if (q.outcome !== "queued") return q.outcome;
    // The read-back only confirms: a drop the save channel reports is "changed" at once, not after a wait.
    const stop = new AbortController();
    const read = verifyExcludedStored(deps.threadId, deps.tabId, deps.panel, samples, run, deps.budgetMs, 600, stop.signal);
    if (!q.dropped) return await read;
    // `givenUp` (the save was abandoned after repeated conflicts) says nothing about the manifest: a failure
    // that keeps the remedy and the retry. Only a drop for a manifest that differs is `changed`.
    const out = await Promise.race([read, q.dropped.then((why) => (why === "givenUp" ? ("failed" as const) : ("changed" as const)))]);
    stop.abort(); // a drop that won ends the polling; a read-back that won leaves nothing to stop
    return out;
  } catch {
    return "failed";
  } finally {
    inFlight.delete(key);
  }
}

/** An exclusion the user asked for that the graph does not hold yet; kept on the workbench after the
 *  decision strip is gone, so it can still be done (`uncertain`: the decision itself is not confirmed). */
export type ExclusionRemedyInfo = {
  tabId: string;
  samples: string[];
  run: ManifestRef | null;
  uncertain?: { group: string; pass: number; action: DecisionAction };
};

/** The remedies by tab: one tab's outcome never touches another tab's. */
export function withRemedy(
  prev: Readonly<Record<string, ExclusionRemedyInfo>>,
  tabId: string,
  info: ExclusionRemedyInfo | null,
): Record<string, ExclusionRemedyInfo> {
  if (info === null) {
    if (!(tabId in prev)) return prev as Record<string, ExclusionRemedyInfo>;
    const next = { ...prev };
    delete next[tabId];
    return next;
  }
  return { ...prev, [tabId]: info };
}
