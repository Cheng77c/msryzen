"use client";

import { Beaker, Plus, RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/ui/empty-state";
import { listSweeps } from "@/lib/sweep-api";
import type { SweepRun } from "@/lib/sweep-types";
import { SweepCard } from "./sweep-card";
import { usePollingFetch } from "./hooks/use-polling-fetch";
import { useT } from "@/i18n";

export function SweepListView({
  onOpenDetail,
  onStartClick,
  threadId,
}: {
  onOpenDetail: (runId: string) => void;
  onStartClick: () => void;
  threadId?: string | null;
}) {
  const t = useT();
  const { data: runs, error, loading, refetch } = usePollingFetch<SweepRun[]>(
    () => listSweeps(undefined, threadId ?? undefined),
    10_000,
    [threadId],
  );

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between gap-2 border-b border-line px-4 py-2.5">
        <h2 className="text-sm font-medium text-foreground">
          {t("sweep.title")}
          {runs && runs.length > 0 && (
            <span className="ml-1.5 text-xs font-normal text-fg-subtle">{runs.length}</span>
          )}
        </h2>
        <div className="flex items-center gap-1.5">
          <Button
            variant="ghost"
            size="icon"
            onClick={() => void refetch()}
            disabled={loading}
            className="size-8"
            aria-label={t("sweep.refresh")}
            title={t("sweep.refresh")}
          >
            <RefreshCw className={loading ? "size-3.5 animate-spin" : "size-3.5"} />
          </Button>
          {runs && runs.length > 0 && (
            <Button size="sm" onClick={onStartClick} className="h-8 gap-1.5 rounded-full px-3">
              <Plus className="size-3.5" />
              {t("sweep.new")}
            </Button>
          )}
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto p-3">
        {error && (
          <div role="alert" className="rounded-lg border border-danger/30 bg-danger/10 p-3 text-xs text-danger">
            {t("sweep.list.failed", { message: error.message })}
          </div>
        )}
        {!runs && !error && (
          <div className="flex flex-col gap-2" aria-label={t("sweep.list.loading")}>
            {[0, 1, 2].map((i) => (
              <div key={i} className="h-[4.25rem] animate-pulse rounded-xl bg-muted" />
            ))}
          </div>
        )}
        {runs && runs.length === 0 && (
          <EmptyState
            icon={<Beaker className="size-5" strokeWidth={1.6} />}
            title={t("sweep.list.emptyTitle")}
            hint={t("sweep.list.empty")}
            action={
              <Button onClick={onStartClick} className="h-9 gap-1.5 rounded-full px-4">
                <Plus className="size-4" />
                {t("sweep.new")}
              </Button>
            }
          />
        )}
        {runs && runs.length > 0 && (
          <div className="flex flex-col gap-2">
            {runs.map((r) => (
              <SweepCard key={r.run_id} run={r} onClick={() => onOpenDetail(r.run_id)} />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
