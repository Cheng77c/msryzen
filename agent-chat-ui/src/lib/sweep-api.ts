/**
 * Thin fetch wrappers for /api/autosearch endpoints.
 *
 * All functions throw on non-2xx; callers decide how to surface errors
 * (toast, banner, or silent retry in polling hooks).
 */
import type {
  CandidateModifications,
  CycleStageOutput,
  HypothesisRow,
  SteeringEntry,
  TrialsView,
  ScratchEntry,
  StartSweepBody,
  StartSweepResult,
  SteeringResult,
  SweepCycle,
  SweepResults,
  SweepRun,
  SweepStatus,
} from "./sweep-types";

const base = "/api/autosearch";

async function jsonOrThrow<T>(r: Response): Promise<T> {
  if (!r.ok) {
    // The API explains a rejected request in `detail` (e.g. a mode that was
    // given an msalign it cannot use); surface it instead of the bare status.
    let detail = "";
    try {
      const body = await r.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      /* not JSON */
    }
    throw new Error(detail ? `${r.status}: ${detail}` : `${r.status} ${r.statusText}`);
  }
  return r.json() as Promise<T>;
}

export async function startSweep(
  body: StartSweepBody,
): Promise<StartSweepResult> {
  const r = await fetch(base, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return jsonOrThrow<StartSweepResult>(r);
}

export async function listSweeps(
  state?: string,
  threadId?: string,
): Promise<SweepRun[]> {
  const qs = new URLSearchParams();
  if (state) qs.set("state", state);
  if (threadId) qs.set("thread_id", threadId);
  const url = qs.toString() ? `${base}?${qs.toString()}` : base;
  const data = await jsonOrThrow<{ runs: SweepRun[] }>(await fetch(url));
  return data.runs;
}

export async function getSweepStatus(
  runId: string,
): Promise<SweepStatus | null> {
  const r = await fetch(`${base}/${runId}`);
  if (r.status === 404) return null;
  return jsonOrThrow<SweepStatus>(r);
}

export async function getCycles(runId: string): Promise<SweepCycle[]> {
  const data = await jsonOrThrow<{ cycles: SweepCycle[] }>(
    await fetch(`${base}/${runId}/cycles`),
  );
  return data.cycles;
}

/** Per-stage outputs for one cycle (Reasoning UI). */
export async function getCycleStages(
  runId: string,
  cycleId: number,
): Promise<CycleStageOutput[]> {
  const data = await jsonOrThrow<{ stages: CycleStageOutput[] }>(
    await fetch(`${base}/${runId}/cycles/${cycleId}/stages`),
  );
  return data.stages;
}

/** All hypotheses emitted across the run + verdict trail. */
export async function getHypotheses(runId: string): Promise<HypothesisRow[]> {
  const data = await jsonOrThrow<{ hypotheses: HypothesisRow[] }>(
    await fetch(`${base}/${runId}/hypotheses`),
  );
  return data.hypotheses;
}

export async function getScratch(runId: string): Promise<ScratchEntry[]> {
  const data = await jsonOrThrow<{ entries: ScratchEntry[] }>(
    await fetch(`${base}/${runId}/scratch`),
  );
  return data.entries;
}

export async function getLog(runId: string, lines = 200): Promise<string> {
  const data = await jsonOrThrow<{ text: string }>(
    await fetch(`${base}/${runId}/log?lines=${lines}`),
  );
  return data.text;
}

export async function pauseSweep(runId: string) {
  return jsonOrThrow<{ ok: boolean; new_state?: string }>(
    await fetch(`${base}/${runId}/pause`, { method: "POST" }),
  );
}

export async function resumeSweep(runId: string, maxCycles?: number) {
  const qs = maxCycles != null ? `?max_cycles=${maxCycles}` : "";
  return jsonOrThrow<{ run_id: string; pid: number }>(
    await fetch(`${base}/${runId}/resume${qs}`, { method: "POST" }),
  );
}

export async function retryLatestDegraded(runId: string): Promise<void> {
  const r = await fetch(`${base}/${runId}/retry-latest-degraded`, { method: "POST" });
  await jsonOrThrow<{ run_id: string; pid: number }>(r);
}

export async function abortSweep(runId: string) {
  return jsonOrThrow<{ ok: boolean; new_state?: string }>(
    await fetch(`${base}/${runId}/abort`, { method: "POST" }),
  );
}

export async function deleteSweep(runId: string) {
  return jsonOrThrow<{ ok: boolean }>(
    await fetch(`${base}/${runId}`, { method: "DELETE" }),
  );
}

/** Terminal results (best params + PFM@1%FDR + diagnostics). null until finalized. */
export async function getResults(runId: string): Promise<SweepResults | null> {
  return jsonOrThrow<SweepResults | null>(await fetch(`${base}/${runId}/results`));
}

/** Open-search: recovered known PTMs + candidate-novel masses. null until finalized. */
export async function getCandidateModifications(
  runId: string,
): Promise<CandidateModifications | null> {
  return jsonOrThrow<CandidateModifications | null>(
    await fetch(`${base}/${runId}/candidate-modifications`),
  );
}

/** Non-blocking human steering (FR-13). Applies at the next cycle boundary. */
export async function injectSteering(
  runId: string,
  directive: string,
): Promise<SteeringResult> {
  return jsonOrThrow<SteeringResult>(
    await fetch(`${base}/${runId}/steering`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ directive }),
    }),
  );
}

export async function getTrials(runId: string): Promise<TrialsView> {
  return jsonOrThrow<TrialsView>(
    await fetch(`${base}/${encodeURIComponent(runId)}/trials`),
  );
}

export async function getSteering(runId: string): Promise<SteeringEntry[]> {
  const d = await jsonOrThrow<{ directives: SteeringEntry[] }>(
    await fetch(`${base}/${encodeURIComponent(runId)}/steering`),
  );
  return d.directives;
}
