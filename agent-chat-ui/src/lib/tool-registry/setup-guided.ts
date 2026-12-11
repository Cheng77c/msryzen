// Typed client for guided acquisition: programs the user downloads personally after
// accepting the vendor's license. A guided task waits for the user, then resumes with
// the downloaded programs and ends by linking them.

import type { RestrictedToolCatalogSpec, ToolTaskSnapshot } from "./setup";
import { WRITE_MS, requestJson } from "./setup-http";

export const GUIDED_REASON = "manual_download_and_license";

export type GuidedSuiteStep = {
  suite_id: string;
  version: string;
  source: string | null;
  download_url: string | null;
  license_url: string | null;
  instructions: string | null;
  expected_file: string | null;
  expected_sha256: string | null;
};

export type GuidedResumeRequest = {
  paths_by_suite: Record<string, string>;
  accepted_license: boolean;
};

export const startGuidedBatch = (suites: string[]): Promise<ToolTaskSnapshot> =>
  requestJson<ToolTaskSnapshot>("POST", "/guided/batch", { body: { suites }, timeoutMs: WRITE_MS });

export const resumeGuidedTask = (taskId: string, req: GuidedResumeRequest): Promise<ToolTaskSnapshot> =>
  requestJson<ToolTaskSnapshot>("POST", `/tasks/${encodeURIComponent(taskId)}/resume`, {
    body: req,
    timeoutMs: WRITE_MS,
  });

/** Tools whose release entry says the user must download them personally (case ③). */
export const needsGuidedAcquire = (spec: Pick<RestrictedToolCatalogSpec, "acquire">): boolean =>
  spec.acquire === "nesvilab_upgrader";

export const isGuidedAwaiting = (task: ToolTaskSnapshot): boolean =>
  task.status === "awaiting_user" && task.awaiting_reason === GUIDED_REASON;

const optionalString = (value: unknown): string | null => (typeof value === "string" ? value : null);

const toStep = (raw: unknown): GuidedSuiteStep | null => {
  if (!raw || typeof raw !== "object") return null;
  const rec = raw as Record<string, unknown>;
  if (typeof rec.suite_id !== "string" || typeof rec.version !== "string") return null;
  return {
    suite_id: rec.suite_id,
    version: rec.version,
    source: optionalString(rec.source),
    download_url: optionalString(rec.download_url),
    license_url: optionalString(rec.license_url),
    instructions: optionalString(rec.instructions),
    expected_file: optionalString(rec.expected_file),
    expected_sha256: optionalString(rec.expected_sha256),
  };
};

export const guidedStepsOf = (task: ToolTaskSnapshot): GuidedSuiteStep[] => {
  const suites = task.awaiting_payload?.suites;
  if (!Array.isArray(suites)) return [];
  return suites.map(toStep).filter((step): step is GuidedSuiteStep => step !== null);
};

/** Suite ids named by a task's ``suite@version`` targets. */
export const taskSuiteIds = (task: ToolTaskSnapshot): string[] =>
  task.targets.map((target) => target.split("@", 1)[0]);
