import type { ToolSetupT } from "@/i18n/tool-setup";
import type { ScanCandidate } from "@/lib/tool-registry/setup";
import type { AdoptRestrictedRequest, AdoptRestrictedResponse } from "@/lib/tool-registry/setup-adopt";
import type { SettingsStatusTone } from "./shared";
import { describeSetupError, displayToolName } from "./tool-setup-helpers";

export type CandidateState = "matched" | "mismatch" | "installed";

export const candidateStateOf = (c: ScanCandidate, adoptedPaths?: ReadonlySet<string>): CandidateState => {
  if (c.already_installed || adoptedPaths?.has(c.path)) return "installed";
  return c.sha256_matched ? "matched" : "mismatch";
};

export const CANDIDATE_TONE: Record<CandidateState, SettingsStatusTone> = {
  matched: "ok",
  mismatch: "warn",
  installed: "off",
};

export const CANDIDATE_KEY = {
  matched: "setup.scan.status.matched",
  mismatch: "setup.scan.status.mismatch",
  installed: "setup.scan.status.installed",
} as const;

export const updateStringSet = (
  prev: ReadonlySet<string>,
  value: string,
  checked: boolean,
): Set<string> => {
  const next = new Set(prev);
  if (checked) next.add(value);
  else next.delete(value);
  return next;
};

export async function adoptCandidatesSerially(params: {
  candidates: readonly ScanCandidate[];
  signal: AbortSignal;
  t: ToolSetupT;
  onAdopt: (name: string, req: AdoptRestrictedRequest) => Promise<AdoptRestrictedResponse>;
}): Promise<{ succeeded: ScanCandidate[]; failures: string[] }> {
  const succeeded: ScanCandidate[] = [];
  const failures: string[] = [];
  for (const cand of params.candidates) {
    if (params.signal.aborted) break;
    try {
      await params.onAdopt(cand.tool, { path: cand.path });
      if (params.signal.aborted) break;
      succeeded.push(cand);
    } catch (err) {
      if (params.signal.aborted || (err instanceof DOMException && err.name === "AbortError")) break;
      const label = displayToolName(cand.tool, params.t);
      failures.push(`${label}: ${describeSetupError(err, params.t).message}`);
    }
  }
  return { succeeded, failures };
}
