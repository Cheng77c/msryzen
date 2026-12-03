"use client";

/**
 * Secondary, collapsed-by-default runner log. Fetches only while expanded
 * (faster cadence while the run is live). Lives at the bottom of the right
 * column so it never competes with the climb / reasoning narrative.
 */
import { useState } from "react";
import { ChevronDown, Terminal } from "lucide-react";
import { getLog } from "@/lib/sweep-api";
import { useAutosearchT } from "@/i18n/autosearch";
import { Skeleton } from "@/components/ui/skeleton";
import { usePollingFetch } from "../hooks/use-polling-fetch";
import { displayLog } from "./progress-log";

export function LogViewer({ runId, running, log: suppliedLog, logError, embedded = false }: {
  runId: string;
  running: boolean;
  log?: string | null;
  logError?: Error | null;
  embedded?: boolean;
}) {
  const as = useAutosearchT();
  const [open, setOpen] = useState(false);
  const supplied = suppliedLog !== undefined;
  const fetched = usePollingFetch<string>(
    open && !supplied ? () => getLog(runId, 300) : null,
    running ? 4_000 : 60_000,
    [runId, open],
  );
  const log = supplied ? suppliedLog : fetched.data;
  const error = supplied ? logError : fetched.error;

  return (
    <div className={embedded ? "border-t border-line pt-3" : "border-t border-line px-6 py-3"}>
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full items-center gap-2 text-xs font-semibold text-fg-muted hover:text-foreground"
      >
        <Terminal className="size-3.5" />
        {as("as.runnerLog")}
        <ChevronDown className={`ml-auto size-4 transition ${open ? "rotate-180" : ""}`} />
      </button>
      {open && log == null && !error && <Skeleton className="mt-3 h-24 w-full" />}
      {open && log == null && error && <p className="mt-3 text-xs text-fg-muted">{as("as.progress.logUnavailable")}</p>}
      {open && log != null && (
        <pre className="mt-3 max-h-56 overflow-auto whitespace-pre-wrap rounded-lg bg-muted p-3 font-mono text-[11px] leading-relaxed text-fg-muted">
          {log ? displayLog(log, as("as.progress.hidden")) : as("as.empty")}
        </pre>
      )}
    </div>
  );
}
