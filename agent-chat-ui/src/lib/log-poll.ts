/** Delay before the next /api/logs poll, or null when polling should stop
 *  (400/403/404: the request itself is refused, retrying cannot help).
 *  `status` is the HTTP status of the last answer (null: the request failed). */
export function nextLogPollDelay(
  status: number | null,
  baseMs: number,
  failures: number,
): number | null {
  if (status !== null && status >= 200 && status < 300) return baseMs;
  if (status === 400 || status === 403 || status === 404) return null;
  return Math.min(baseMs * 2 ** failures, 30000);
}

/** Query for one /api/logs poll. The session id lets a demo deployment tell which
 *  session workspace the log belongs to; without it the backend answers 403. */
export function logPollParams(
  outputDir: string,
  offset: number,
  threadId: string | null,
): URLSearchParams {
  const params = new URLSearchParams({ output_dir: outputDir, offset: String(offset) });
  if (threadId) params.set("thread_id", threadId);
  return params;
}
