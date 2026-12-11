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
  resetKey?: unknown,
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
  const genRef = useRef(0);
  const prevResetKeyRef = useRef(resetKey);
  const fetcherRef = useRef(fetcher);

  useEffect(() => {
    fetcherRef.current = fetcher;
  }, [fetcher]);

  const refetch = useCallback(async () => {
    const fn = fetcherRef.current;
    if (!fn) return;
    const gen = genRef.current;
    setLoading(true);
    try {
      const v = await fn();
      if (gen !== genRef.current) return;
      setData(v);
      setError(null);
      failRef.current = 0;
      setConsecutiveFailures(0);
    } catch (e) {
      if (gen !== genRef.current) return;
      setError(e as Error);
      failRef.current += 1;
      setConsecutiveFailures(failRef.current);
    } finally {
      if (gen === genRef.current) {
        setLoading(false);
        setSettled(true);
      }
    }
  }, []);

  const enabled = fetcher !== null;

  useEffect(() => {
    const resetChanged = !Object.is(prevResetKeyRef.current, resetKey);
    prevResetKeyRef.current = resetKey;
    genRef.current += 1;
    failRef.current = 0;
    setConsecutiveFailures(0);
    setSettled(false);

    if (!enabled || resetChanged) {
      setData(null);
      setError(null);
      setLoading(false);
    }
    if (!enabled) return;

    let active = true;
    let timer: ReturnType<typeof setTimeout> | null = null;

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
      genRef.current += 1;
      if (timer) clearTimeout(timer);
      document.removeEventListener("visibilitychange", onVis);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- dynamic caller dependency array
  }, [enabled, intervalMs, refetch, resetKey, ...deps]);

  return { data, error, loading, consecutiveFailures, settled, refetch };
}
