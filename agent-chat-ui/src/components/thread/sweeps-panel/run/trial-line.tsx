"use client";

/**
 * One trial as a line of text: which tool's knob moved from what to what, the
 * count it reached, the paired evidence and the verdict word. Weight and tone
 * carry the verdict; there are no coloured chips.
 */
import { cn } from "@/lib/utils";
import { useAutosearchT, type AutosearchKey } from "@/i18n/autosearch";
import {
  fmtP,
  fmtValue,
  type ParamChange,
  type TrialRow,
  type TrialVerdict,
} from "./run-view";

const VERDICT_TONE: Record<TrialVerdict, string> = {
  baseline: "text-fg-muted",
  resolved_gain: "font-semibold text-foreground",
  suggestive_gain: "text-foreground",
  resolved_loss: "font-medium text-fg-muted",
  suggestive_loss: "text-fg-muted",
  noise: "text-fg-subtle",
  inert: "text-fg-subtle",
  no_change: "text-fg-subtle",
  confounded: "text-fg-subtle",
  no_reference: "text-fg-subtle",
  suspect_gain: "font-medium text-warning",
  failed: "font-medium text-danger",
};

export function VerdictText({ verdict, className }: { verdict: TrialVerdict; className?: string }) {
  const as = useAutosearchT();
  return (
    <span className={cn("whitespace-nowrap", VERDICT_TONE[verdict], className)}>
      {as(`as.v.${verdict}` as AutosearchKey)}
    </span>
  );
}

export function ToolTag({ tool }: { tool: string }) {
  return (
    <span className="inline-block min-w-[3.25rem] font-mono text-[12px] text-fg-subtle">{tool}</span>
  );
}

function Value({ v }: { v: unknown }) {
  const as = useAutosearchT();
  const s = fmtValue(v);
  return s == null ? <span className="text-fg-subtle">{as("as.default")}</span> : <>{s}</>;
}

/** `param  old → new`, one per line, grouped by tool (deconvolution first). */
export function ParamDiff({ changes, dense = false }: { changes: ParamChange[]; dense?: boolean }) {
  if (changes.length === 0) return null;
  return (
    <div className={cn("flex flex-col", dense ? "gap-0.5" : "gap-1")}>
      {changes.map((c) => (
        <div key={`${c.tool}.${c.param}`} className="flex min-w-0 items-baseline gap-2 font-mono text-[13px]">
          <ToolTag tool={c.tool} />
          <span className="truncate text-foreground">{c.param}</span>
          <span className="shrink-0 text-fg-muted">
            <Value v={c.from} /> <span className="text-fg-subtle">→</span>{" "}
            <span className="text-foreground">
              <Value v={c.to} />
            </span>
          </span>
        </div>
      ))}
    </div>
  );
}

export function PairedText({ t }: { t: TrialRow }) {
  const as = useAutosearchT();
  if (!t.paired) return null;
  return (
    <span className="font-mono text-[12px] text-fg-muted">
      {as("as.v.paired", {
        gained: t.paired.gained ?? 0,
        lost: t.paired.lost ?? 0,
        p: fmtP(t.paired.p_two_sided),
      })}
    </span>
  );
}
