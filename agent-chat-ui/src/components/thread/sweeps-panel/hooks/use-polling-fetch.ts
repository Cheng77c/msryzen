/**
 * Generic polling-fetch hook with visibility-aware throttling + error backoff.
 *
 * - Calls `fetcher` immediately, then every `intervalMs` while the tab is
 *   visible. Pauses on `visibilitychange → hidden`; re-fetches on resume.
 * - On consecutive failures the retry interval grows linearly with the failure
 *   count (capped at 4×) so a 500ing backend isn't hammered.
 *   `consecutiveFailures` is exposed so callers can surface a connection banner.
 * - Pass `fetcher=null` to disable.
 */
import { useCallback, useEffect, useRef, useState } from "react";

const MAX_BACKOFF_MULT = 4;

export function usePollingFetch<T>(
  fetcher: (() => Promise<T>) | null,
  intervalMs: number,
  deps: unknown[] = [],
): {
  data: T | null;
  error: Error | null;
  loading: boolean;
  consecutiveFailures: number;
  settled: boolean;
  refetch: () => Promise<void>;
} {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const [loading, setLoading] = useState(false);
  const [consecutiveFailures, setConsecutiveFailures] = useState(0);
  const [settled, setSettled] = useState(false);
  const failRef = useRef(0);
  const fetcherRef = useRef(fetcher);

  useEffect(() => {
    fetcherRef.current = fetcher;
  }, [fetcher]);

  const refetch = useCallback(async () => {
    const fn = fetcherRef.current;
    if (!fn) return;
    setLoading(true);
    try {
      const v = await fn();
      setData(v);
      setError(null);
      failRef.current = 0;
      setConsecutiveFailures(0);
    } catch (e) {
      setError(e as Error);
      failRef.current += 1;
      setConsecutiveFailures(failRef.current);
    } finally {
      setLoading(false);
      setSettled(true);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!fetcher) return;
    let active = true;
    let timer: ReturnType<typeof setTimeout> | null = null;

    // Reset transient counters when the polling target (deps) changes, so a
    // stale backoff multiplier / failure count / settled flag from a previous
    // target can't bleed into the new one. No-ops on first mount.
    failRef.current = 0;
    setConsecutiveFailures(0);
    setSettled(false);

    const tick = async () => {
      if (!active || document.hidden) return;
      await refetch();
      if (active && !document.hidden) {
        const mult = Math.min(failRef.current + 1, MAX_BACKOFF_MULT);
        timer = setTimeout(tick, intervalMs * mult);
      }
    };

    void tick();

    const onVis = () => {
      if (!document.hidden && active) {
        if (timer) clearTimeout(timer);
        void tick();
      }
    };
    document.addEventListener("visibilitychange", onVis);

    return () => {
      active = false;
      if (timer) clearTimeout(timer);
      document.removeEventListener("visibilitychange", onVis);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [intervalMs, refetch, ...deps]);

  return { data, error, loading, consecutiveFailures, settled, refetch };
}
