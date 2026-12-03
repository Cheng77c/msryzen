// The thread's AutoSearch runs and registered outputs, fetched once per thread (and again when
// `enabled` turns on). Only asked while the workbench would otherwise show an empty canvas.
import { useEffect, useState } from "react";

import { fetchThreadOutcomes, NO_OUTCOMES, type ThreadOutcomes } from "@/lib/thread-outcomes";

export function useThreadOutcomes(threadId: string | null | undefined, enabled: boolean): ThreadOutcomes {
  const [outcomes, setOutcomes] = useState<ThreadOutcomes>(NO_OUTCOMES);
  useEffect(() => {
    if (!threadId || !enabled) return;
    const ctl = new AbortController();
    void fetchThreadOutcomes(threadId, ctl.signal).then((o) => {
      if (!ctl.signal.aborted) setOutcomes(o);
    });
    return () => ctl.abort();
  }, [threadId, enabled]);
  return outcomes;
}
