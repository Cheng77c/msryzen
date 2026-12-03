"use client";

import { useEffect, useState } from "react";
import { SweepListView } from "./sweep-list-view";
import { StartSweepForm } from "./start-sweep-form";
import { RunDetail } from "./run/run-detail";

type View =
  | { kind: "list" }
  | { kind: "detail"; runId: string };

export function SweepsPanel({
  onClose,
  workspacePath,
  threadId,
  initialRunId,
}: {
  onClose: () => void;
  workspacePath?: string | null;
  threadId?: string | null;
  /** When set, open straight to this run's detail dashboard (auto-pop-out). */
  initialRunId?: string | null;
}) {
  const [view, setView] = useState<View>(
    initialRunId ? { kind: "detail", runId: initialRunId } : { kind: "list" },
  );
  const [startOpen, setStartOpen] = useState(false);

  // A new auto-open target (agent started another sweep) jumps to its detail.
  useEffect(() => {
    if (initialRunId) setView({ kind: "detail", runId: initialRunId });
  }, [initialRunId]);

  return (
    <div className="flex h-full w-full flex-col bg-card">
      {view.kind === "list" ? (
        <div className="min-h-0 flex-1">
          <SweepListView
            threadId={threadId}
            onOpenDetail={(runId) => setView({ kind: "detail", runId })}
            onStartClick={() => setStartOpen(true)}
          />
        </div>
      ) : (
        // Detail fills the right-side panel column (chat stays on the left).
        <RunDetail
          runId={view.runId}
          onBack={() => setView({ kind: "list" })}
          onClose={onClose}
        />
      )}

      {startOpen && (
        <StartSweepForm
          workspacePath={workspacePath}
          threadId={threadId}
          onClose={() => setStartOpen(false)}
          onStarted={(runId) => {
            setStartOpen(false);
            setView({ kind: "detail", runId });
          }}
        />
      )}
    </div>
  );
}
