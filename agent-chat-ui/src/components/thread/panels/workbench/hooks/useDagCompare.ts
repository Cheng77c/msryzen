// The comparison of the selected graphs (design §5.3): fetched once when the
// page opens and once whenever the target changes (graphs, baseline, a member's
// run starting or ending). Never polled.
//
// Each request carries a generation and the key of its target. An answer is
// applied only if both are still current; otherwise it is dropped. One time
// limit covers the request's headers and body (`fetchDagCompare`). A failure is
// a state of its own, never an empty table, and `retry` asks again.
import { useCallback, useEffect, useRef, useState } from "react";

import {
  compareKey,
  fetchDagCompare,
  type CompareBy,
  type CompareResult,
  type DagCompare,
  type CompareErrorKind,
} from "@/lib/dag-compare";

export type DagCompareState =
  | { status: "loading" }
  | { status: "ok"; data: DagCompare }
  | { status: "error"; kind: CompareErrorKind; httpStatus?: number; message?: string };

type Fetcher = typeof fetchDagCompare;

export function useDagCompare(
  threadId: string | null,
  tabIds: readonly string[],
  baseline: string,
  /** Changes when a member's run starts or ends: the numbers are asked again. */
  refresh: string,
  fetcher: Fetcher = fetchDagCompare,
  by: CompareBy = "tabs",
): { state: DagCompareState; retry: () => void } {
  const key = threadId ? compareKey(threadId, tabIds, baseline, refresh, by) : "";
  const [held, setHeld] = useState<{ key: string; result: CompareResult } | null>(null);
  const [attempt, setAttempt] = useState(0);
  const generation = useRef(0);
  const current = useRef(key);
  current.current = key;

  useEffect(() => {
    if (!threadId || tabIds.length < 2) return;
    const mine = ++generation.current;
    const ctl = new AbortController();
    const asked = key;
    void fetcher(threadId, tabIds, baseline, { signal: ctl.signal, by }).then(
      (result) => {
        if (mine !== generation.current || asked !== current.current) return; // not for the target now
        setHeld({ key: asked, result });
      },
      () => {
        /* superseded: the caller that aborted has moved on */
      },
    );
    return () => ctl.abort();
    // `key` stands for threadId, tabIds, baseline, refresh and by.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, attempt]);

  const retry = useCallback(() => {
    setHeld(null);
    setAttempt((n) => n + 1);
  }, []);

  if (!held || held.key !== key) return { state: { status: "loading" }, retry };
  const r = held.result;
  return {
    state: r.ok
      ? { status: "ok", data: r.data }
      : { status: "error", kind: r.kind, httpStatus: r.status, message: r.message },
    retry,
  };
}
