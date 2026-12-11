"use client";

import { useState } from "react";
import { Skeleton } from "@/components/ui/skeleton";
import { cn } from "@/lib/utils";
import { useAutosearchT } from "@/i18n/autosearch";
import type { EvidenceRecord } from "@/lib/sweep-types";
import { groupEvidenceByKind, summarizePayload } from "./harness-helpers";

type EvidenceCardProps = {
  record: EvidenceRecord;
  compact: boolean;
};

function EvidenceCard(props: EvidenceCardProps) {
  const { record, compact } = props;
  const as = useAutosearchT();
  const pct = Number.isFinite(record.confidence)
    ? Math.round(Math.max(0, Math.min(1, record.confidence)) * 100)
    : null;
  const pairs = summarizePayload(record.payload, compact ? 3 : 5);

  return (
    <li
      className="flex flex-col gap-1.5 rounded-lg border border-line bg-card px-3 py-2 text-xs"
      data-testid="evidence-record"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="font-mono text-[11px] text-fg-muted">
          {as("as.harness.sourceTrial", { id: record.source_trial_id })}
        </span>
        {pct !== null && (
          <span className="rounded-full bg-muted px-2 py-0.5 font-mono text-[11px] tabular-nums text-foreground">
            {as("as.harness.confidence", { pct })}
          </span>
        )}
      </div>
      {pairs.length > 0 && (
        <dl className="flex flex-wrap gap-x-3 gap-y-1 font-mono text-[11px] text-foreground">
          {pairs.map((entry) => (
            <div key={entry.key} className="flex items-baseline gap-1">
              <dt className="text-fg-subtle">{entry.key}=</dt>
              <dd className="break-all">{entry.value}</dd>
            </div>
          ))}
        </dl>
      )}
      <div className="truncate font-mono text-[11px] text-fg-subtle" title={record.artifact_rel}>
        {as("as.harness.artifact", { path: record.artifact_rel })}
      </div>
    </li>
  );
}

type EvidenceLedgerPanelProps = {
  records: EvidenceRecord[];
  countsByKind?: Record<string, number>;
  loading?: boolean;
  compact?: boolean;
};

export function EvidenceLedgerPanel(props: EvidenceLedgerPanelProps) {
  const { records, countsByKind, loading = false, compact = false } = props;
  const as = useAutosearchT();
  const [activeKind, setActiveKind] = useState<string | null>(null);
  const groups = groupEvidenceByKind(records, countsByKind);

  if (loading && records.length === 0) {
    return <Skeleton className="h-16 w-full" />;
  }

  if (groups.length === 0) {
    return (
      <section className="flex flex-col gap-1.5" data-testid="evidence-ledger">
        <h3 className="text-[13px] font-semibold text-foreground">{as("as.harness.evidenceTitle")}</h3>
        <p className="text-[13px] text-fg-subtle" data-testid="evidence-ledger-empty">
          {as("as.harness.evidenceEmpty")}
        </p>
      </section>
    );
  }

  const effectiveKind = activeKind && groups.some((g) => g.kind === activeKind) ? activeKind : null;
  const visibleGroups = effectiveKind ? groups.filter((g) => g.kind === effectiveKind) : groups;
  const maxPerGroup = compact ? 3 : 20;

  return (
    <section className="flex flex-col gap-3" data-testid="evidence-ledger">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-[13px] font-semibold text-foreground">{as("as.harness.evidenceTitle")}</h3>
        <span className="font-mono text-xs tabular-nums text-fg-subtle">
          {as("as.harness.evidenceCount", { n: records.length })}
        </span>
      </div>

      {groups.length > 1 && (
        <div className="flex flex-wrap gap-1">
          <button
            type="button"
            onClick={() => setActiveKind(null)}
            className={cn(
              "rounded-full px-2 py-0.5 text-[11px] transition-colors",
              effectiveKind === null
                ? "bg-foreground text-background"
                : "bg-muted text-fg-muted hover:text-foreground",
            )}
          >
            {as("as.harness.evidenceAll")} ({records.length})
          </button>
          {groups.map((group) => (
            <button
              key={group.kind}
              type="button"
              onClick={() => setActiveKind(group.kind)}
              className={cn(
                "rounded-full px-2 py-0.5 font-mono text-[11px] transition-colors",
                effectiveKind === group.kind
                  ? "bg-foreground text-background"
                  : "bg-muted text-fg-muted hover:text-foreground",
              )}
            >
              {group.kind} ({group.count})
            </button>
          ))}
        </div>
      )}

      <div className="flex flex-col gap-3">
        {visibleGroups.map((group) => (
          <div
            key={group.kind}
            className="flex flex-col gap-1.5"
            data-testid="evidence-group"
            data-kind={group.kind}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono text-xs font-semibold text-foreground">{group.kind}</span>
              <span className="rounded-full bg-muted px-2 py-0.5 font-mono text-[11px] tabular-nums text-fg-muted">
                {group.count}
              </span>
            </div>
            <ul className="flex flex-col gap-1.5">
              {group.records.slice(0, maxPerGroup).map((rec) => (
                <EvidenceCard key={rec.evidence_id} record={rec} compact={compact} />
              ))}
            </ul>
          </div>
        ))}
      </div>
    </section>
  );
}
