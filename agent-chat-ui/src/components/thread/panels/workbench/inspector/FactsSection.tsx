// FactsSection — the result facts of one run (design §10.2, C11).
//
// The framework computes, the model and the user judge. This renders the
// numbers and only the numbers: no verdict, no threshold of its own, no red.
// `facts_status` other than "ok" is reported as a neutral note saying some
// figures could not be computed — never as a failure of the run itself.
//
// A node from before C11 carries no facts at all; then this renders nothing.
"use client";

import React, { useEffect, useState } from "react";

import { useT, type TranslationKey } from "@/i18n";
import { useCompareCode, useCompareT } from "@/i18n/compare";

type CountFact = { file?: string; count?: number; proteins?: number; coverage?: FactCoverage };

/** What a fact read (phase 4 A1): files matched and read, rows streamed, whether that is all of it. */
export type FactCoverage = {
  files_considered?: number; files_read?: number; rows_read?: number | null;
  complete?: boolean | null; why?: string | null;
};

export type Facts = {
  psm?: {
    file?: string; rows?: number; target?: number; decoy?: number;
    target_at_q?: number; q_threshold?: number; q_in_range?: boolean;
    coverage?: FactCoverage;
    /** Why `target` / `decoy` / a FDR estimate are absent or what they rest on. */
    decoy_status?: string;
  };
  identifications?: CountFact;
  database?: { file?: string; has_decoys?: boolean; decoy_prefix?: string };
  facts_status?: string;
  // B1b adds spectra / features / proteoforms, all shaped like CountFact.
  [key: string]: unknown;
};

/** Items with a bespoke rendering; anything else shaped like a count object
 *  falls through to the generic "name: count" row. */
const NAMED = new Set(["psm", "identifications", "database", "facts_status"]);

const COUNT_LABEL_KEYS: Record<string, TranslationKey> = {
  spectra: "facts.spectra",
  features: "facts.features",
  proteoforms: "facts.proteoforms",
};

async function fetchFacts(nodeId: string): Promise<Facts | null> {
  try {
    const r = await fetch(`/api/nodes?node_ids=${encodeURIComponent(nodeId)}`, {
      cache: "no-store",
    });
    if (!r.ok) return null;
    const body = (await r.json()) as {
      nodes?: Array<{ metadata?: { execution?: { facts?: Facts } } }>;
    };
    return body.nodes?.[0]?.metadata?.execution?.facts ?? null;
  } catch {
    return null;
  }
}

/** Outputs are absolute paths; only the file name is useful here. */
function baseName(path: string | undefined): string | null {
  if (!path) return null;
  const parts = path.split("/");
  return parts[parts.length - 1] || path;
}

function Row({ label, value }: { label: string; value: React.ReactNode }) {
  if (value === undefined || value === null) return null;
  return (
    <div className="bu-facts__row">
      <span className="bu-facts__label">{label}</span>
      <span className="bu-facts__value">{value}</span>
    </div>
  );
}

/** Shown only when a fact did not read everything it matched: a number without
 *  this note is a total, and one with it is a lower bound. */
function CoverageNote({ coverage }: { coverage?: FactCoverage }) {
  const ct = useCompareT();
  const code = useCompareCode();
  if (!coverage || coverage.complete !== false) return null;
  const items: string[] = [];
  if (typeof coverage.files_read === "number" && typeof coverage.files_considered === "number") {
    items.push(ct("facts.coverage.files", { read: coverage.files_read, considered: coverage.files_considered }));
  }
  // A code is `name` or `name:detail` (unreadable:OSError, missing_column:Spectrum). The name is
  // put in words; the code as the backend wrote it follows as a note.
  let why = "—";
  if (coverage.why) {
    const [name, ...rest] = coverage.why.split(":");
    const detail = rest.join(":");
    why = detail
      ? code("facts.coverage.why", name).replace("{detail}", detail)
      : code("facts.coverage.why", name);
    items.push(ct("facts.coverage.code", { code: coverage.why }));
  }
  return (
    <div className="nd-empty" data-testid="facts-coverage">
      {ct("facts.coverage.partial", { why })}
      {items.length > 0 ? ct("facts.coverage.annot", { items: items.join(ct("compare.listSep")) }) : ""}
    </div>
  );
}

export function FactsSection({ nodeId }: { nodeId: string | null }) {
  const t = useT();
  const ct = useCompareT();
  const code = useCompareCode();
  const [facts, setFacts] = useState<Facts | null>(null);

  useEffect(() => {
    if (!nodeId) {
      setFacts(null);
      return;
    }
    let cancelled = false;
    void fetchFacts(nodeId).then((f) => {
      if (!cancelled) setFacts(f);
    });
    return () => {
      cancelled = true;
    };
  }, [nodeId]);

  if (!facts) return null;

  const { psm, identifications, database, facts_status } = facts;
  const counts = Object.entries(facts).filter(
    (entry): entry is [string, CountFact] =>
      !NAMED.has(entry[0]) &&
      typeof entry[1] === "object" &&
      entry[1] !== null &&
      typeof (entry[1] as CountFact).count === "number",
  );
  const incomplete = facts_status !== undefined && facts_status !== "ok";

  if (!psm && !identifications && !database && counts.length === 0 && !incomplete) {
    return null;
  }

  return (
    <section className="nd-sec" data-testid="facts-section">
      <h4 className="nd-sec__title">{t("workbench.tab.facts")}</h4>

      {psm && (
        <div className="bu-facts" data-testid="facts-psm">
          <Row label={t("facts.psmRows")} value={psm.rows} />
          <Row label="target" value={psm.target} />
          <Row label="decoy" value={psm.decoy} />
          <Row
            label={t("facts.targetAtQ", { q: psm.q_threshold ?? 0.01 })}
            value={psm.target_at_q}
          />
          <Row
            label={t("facts.qInRange")}
            value={
              psm.q_in_range === undefined
                ? undefined
                : t(psm.q_in_range ? "common.yes" : "common.no")
            }
          />
          <Row label={t("common.file")} value={baseName(psm.file)} />
          {psm.decoy_status && psm.decoy_status !== "present" && (
            <Row
              label={ct("facts.decoyStatus")}
              value={<span data-testid="facts-decoy-status">{code("facts.decoyStatus", psm.decoy_status)}</span>}
            />
          )}
          <CoverageNote coverage={psm.coverage} />
        </div>
      )}

      {identifications && (
        <div className="bu-facts" data-testid="facts-identifications">
          <Row label={t("facts.identifications")} value={identifications.count} />
          <Row label={t("facts.proteins")} value={identifications.proteins} />
          <Row label={t("common.file")} value={baseName(identifications.file)} />
          <CoverageNote coverage={identifications.coverage} />
        </div>
      )}

      {database && (
        <div className="bu-facts" data-testid="facts-database">
          <Row
            label={t("facts.hasDecoys")}
            value={
              database.has_decoys === undefined
                ? undefined
                : t(database.has_decoys ? "common.yes" : "common.no")
            }
          />
          <Row label={t("facts.decoyPrefix")} value={database.decoy_prefix} />
          <Row label={t("common.file")} value={baseName(database.file)} />
        </div>
      )}

      {counts.map(([name, value]) => (
        <div className="bu-facts" key={name} data-testid={`facts-${name}`}>
          <Row
            label={COUNT_LABEL_KEYS[name] ? t(COUNT_LABEL_KEYS[name]) : name}
            value={value.count}
          />
          <Row label={t("common.file")} value={baseName(value.file)} />
          <CoverageNote coverage={value.coverage} />
        </div>
      ))}

      {incomplete && (
        <div className="nd-empty" data-testid="facts-status">
          {t("facts.incomplete", { status: facts_status })}
        </div>
      )}
    </section>
  );
}
