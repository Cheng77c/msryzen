import type { JobNodeState } from "@/providers/Stream";

function isMeaningful(value: unknown): boolean {
  return value !== null && value !== undefined && value !== "";
}

export function getJobDebugPayload(job: JobNodeState): Record<string, unknown> {
  const raw: Record<string, unknown> = {
    log_file: job.log_file ?? null,
  };
  return Object.fromEntries(
    Object.entries(raw).filter(([, v]) => isMeaningful(v)),
  );
}

export function hasJobDebugPayload(job: JobNodeState): boolean {
  return Object.keys(getJobDebugPayload(job)).length > 0;
}
