"use client";

import React from "react";

import { Button } from "@/components/ui/button";
import { useToolSetupT } from "@/i18n/tool-setup";
import type { ScanCandidate } from "@/lib/tool-registry/setup";
import { CANDIDATE_KEY, CANDIDATE_TONE, candidateStateOf } from "./scan-bind-helpers";
import { StatusPill } from "./shared";
import { displayToolName } from "./tool-setup-helpers";

type ScanCandidateRowProps = {
  candidate: ScanCandidate;
  adoptedPaths: ReadonlySet<string>;
  selected: boolean;
  disabled: boolean;
  adoptingPath: string | null;
  onToggle: (path: string, checked: boolean) => void;
  onUseLocal: (candidate: ScanCandidate) => void;
};

export function ScanCandidateRow({
  candidate,
  adoptedPaths,
  selected,
  disabled,
  adoptingPath,
  onToggle,
  onUseLocal,
}: ScanCandidateRowProps) {
  const t = useToolSetupT();
  const state = candidateStateOf(candidate, adoptedPaths);
  const selectable = state === "matched";

  return (
    <li className="flex flex-wrap items-center gap-2 rounded-lg border border-line bg-card px-3 py-2 text-[13px]">
      {selectable && (
        <input
          type="checkbox"
          data-testid={`scan-candidate-check-${candidate.tool}`}
          checked={selected}
          disabled={disabled}
          onChange={(e) => onToggle(candidate.path, e.target.checked)}
        />
      )}
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-medium text-foreground">{displayToolName(candidate.tool, t)}</span>
          <span className="font-mono text-[12px] text-fg-muted">{candidate.version}</span>
          <span data-testid={`scan-candidate-status-${candidate.tool}`} data-status={state}>
            <StatusPill status={state} tone={CANDIDATE_TONE[state]} label={t(CANDIDATE_KEY[state])} />
          </span>
        </div>
        <div className="mt-0.5 truncate font-mono text-[11px] text-fg-subtle" title={candidate.path}>
          {candidate.path}
        </div>
        {state === "mismatch" && (
          <div className="mt-0.5 text-[11px] text-fg-muted">{t("setup.discovery.unverifiedNote")}</div>
        )}
      </div>
      {state === "mismatch" && (
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="h-7 shrink-0 text-[12px]"
          disabled={disabled || adoptingPath !== null}
          data-testid={`scan-use-local-${candidate.tool}`}
          onClick={() => onUseLocal(candidate)}
        >
          {adoptingPath === candidate.path
            ? t("setup.discovery.adopting")
            : t("setup.discovery.useLocalVersion")}
        </Button>
      )}
    </li>
  );
}

type ScanAdoptBarProps = {
  selectedCount: number;
  adopting: boolean;
  onAdoptSelected: () => void;
};

export function ScanAdoptBar({ selectedCount, adopting, onAdoptSelected }: ScanAdoptBarProps) {
  const t = useToolSetupT();
  return (
    <div className="flex justify-end">
      <Button
        type="button"
        size="sm"
        disabled={adopting || selectedCount === 0}
        data-testid="scan-adopt-selected"
        onClick={onAdoptSelected}
      >
        {adopting
          ? t("setup.scan.adopting")
          : t("setup.scan.adoptSelected", { count: selectedCount })}
      </Button>
    </div>
  );
}
