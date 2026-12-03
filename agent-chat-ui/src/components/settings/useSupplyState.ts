// The machine scan's state for the tool page. Asked once on open; while the scan has
// not finished it is asked again every few seconds, and when it finishes `onFinished`
// runs (the page then reads the table again). An answer that arrives after a newer
// question was sent, or after the page was left, is dropped.
"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { fetchSupplyState, type SupplyState } from "@/lib/tool-registry/supply";

export const SCAN_POLL_MS = 3000;

export function useSupplyState(onFinished: () => void) {
  const [state, setState] = useState<SupplyState | null>(null);
  const generation = useRef(0);
  const alive = useRef(true);
  const finished = useRef(onFinished);
  finished.current = onFinished;
  const wasIncomplete = useRef(false);

  const refresh = useCallback(async () => {
    const mine = ++generation.current;
    try {
      const next = await fetchSupplyState();
      if (!alive.current || mine !== generation.current) return;
      setState(next);
      if (next && next.complete && wasIncomplete.current) finished.current();
      wasIncomplete.current = !!next && !next.complete;
    } catch {
      // keep what is shown; the next poll (if any) tries again
    }
  }, []);

  useEffect(() => {
    alive.current = true;
    void refresh();
    return () => {
      alive.current = false;
    };
  }, [refresh]);

  // 检测失败不会自己结束，不再空轮询；「重新检测」会重新开始。
  const polling = state !== null && !state.complete && !state.failed;
  useEffect(() => {
    if (!polling) return;
    const id = setInterval(() => void refresh(), SCAN_POLL_MS);
    return () => clearInterval(id);
  }, [polling, refresh]);

  return { state, refresh };
}
