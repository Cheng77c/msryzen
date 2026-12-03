// A run the backend refuses before it starts says why in a `[CODE] detail`
// form: `/dag/submit` answers 400 with `[A] …; [B] …` in one message, and a
// draft run answers 422 with `[CODE] …` in `detail`. The code is for the
// program; the user is shown a written explanation with the original detail
// (the path, the numbers) kept after it. A message without a known code is
// returned as it came, except that the backend's English lead-in is dropped and
// a code we have no explanation for is shown as a plain refusal.
import type { WorkbenchPaletteKey, WorkbenchPaletteT } from "@/i18n/workbench-palette";

const REFUSAL_CODES = [
  "INPUT_NOT_FOUND",
  "INPUT_EMPTY",
  "INPUT_TRUNCATED",
  "INPUT_UNREADABLE",
  "DISK_LOW",
  "DISK_PROBE_FAILED",
  "TOOL_UNAVAILABLE",
  "PATH_TOO_LONG",
  "PARAM_EXTRA_CONFLICT",
  "PARAM_RECORD_DEGRADED",
  "SAMPLES_UNCONFIRMED",
  "SAMPLES_PROJECT_MISMATCH",
  "SAMPLES_EMPTY",
  "SAMPLES_RAW_CONFLICT",
  "SAMPLES_REF_INVALID",
  "SAMPLES_REQUIRED",
  "PAIRING_AMBIGUOUS",
  "PAIRING_UNMATCHED",
  "SHARD_KEY_CLASH",
] as const;

// The backend opens a refusal with an English lead-in; it is not shown.
const LEAD_IN = /^\s*run refused before it started:\s*/i;

const isRefusalCode = (code: string): boolean => (REFUSAL_CODES as readonly string[]).includes(code);

/** One refusal in words: the explanation of `code`, then the backend's detail.
 *  A code with no explanation of its own is told as a plain refusal. */
export function describeIssue(code: string, detail: string, wp: WorkbenchPaletteT): string {
  const title = wp(
    (isRefusalCode(code) ? `wbPal.refuse.${code}` : "wbPal.refuse.OTHER") as WorkbenchPaletteKey,
  );
  return detail.trim() ? wp("wbPal.refuse.line", { title, detail: detail.trim() }) : title;
}

export function describeRefusal(message: string, wp: WorkbenchPaletteT): string {
  const body = message.replace(LEAD_IN, "");
  const issues = [...body.matchAll(/\[([A-Z][A-Z_]+)\]\s*([\s\S]*?)(?=;\s*\[[A-Z][A-Z_]+\]|$)/g)];
  if (issues.length === 0) return body === message ? message : describeIssue("", body, wp);
  return issues.map((m) => describeIssue(m[1], m[2], wp)).join(wp("wbPal.refuse.sep"));
}

// ── Files named by a refusal (E6) ───────────────────────────────────────────
// `bad_files` carries each failed file with its reasons as `[CODE] detail; …`.

/** One coded issue of a message, split the way `describeRefusal` reads it. */
export type RefusalIssue = { code: string; detail: string };

export function splitIssues(message: string): RefusalIssue[] {
  return [...message.matchAll(/\[([A-Z][A-Z_]+)\]\s*([\s\S]*?)(?=;\s*\[[A-Z][A-Z_]+\]|$)/g)].map(
    (m) => ({ code: m[1], detail: m[2].trim() }),
  );
}

/** The last part of a path, whichever separator it uses. */
export function baseName(path: string): string {
  const parts = path.split(/[\\/]+/).filter(Boolean);
  return parts[parts.length - 1] ?? path;
}

/** A failed file's reasons in words. Its own path is shown as its name: the
 *  list already says which file it is, and the full path stays in a tooltip. */
export function describeBadFile(
  reason: string, path: string, wp: WorkbenchPaletteT, sep = "；",
): string {
  const name = baseName(path);
  return splitIssues(reason)
    .map((i) => describeIssue(i.code, i.detail.split(path).join(name), wp))
    .join(sep);
}

/** The issues of `issues` the file list does not already explain: the same code
 *  with the detail a failed file carries (a detail may be followed by a note). */
export function uncoveredIssues(
  issues: readonly RefusalIssue[], bad: ReadonlyArray<{ reason: string }>,
): RefusalIssue[] {
  const named = bad.flatMap((b) => splitIssues(b.reason));
  return issues.filter(
    (i) => !named.some((n) => n.code === i.code && i.detail.startsWith(n.detail)),
  );
}

const SAMPLE_FAILURE_CODES = ["PAIRING_AMBIGUOUS", "PAIRING_UNMATCHED", "SHARD_KEY_CLASH"];

/** The sample-pairing code a failed step carries, in its error code or at the head of its message. */
export function sampleFailureCode(errorCode: string | null | undefined, message: string): string | null {
  const code = errorCode && SAMPLE_FAILURE_CODES.includes(errorCode)
    ? errorCode
    : /\[([A-Z][A-Z_]+)\]/.exec(message)?.[1] ?? null;
  return code && SAMPLE_FAILURE_CODES.includes(code) ? code : null;
}
