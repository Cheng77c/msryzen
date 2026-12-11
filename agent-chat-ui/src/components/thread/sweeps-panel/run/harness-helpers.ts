/**
 * Pure metadata-driven helpers for Search Harness v2 views.
 * Keeps React components small and free of hardcoded program or tool names.
 */
import type { AutosearchKey, AutosearchT } from "@/i18n/autosearch";
import type {
  EvidenceRecord,
  HarnessArchive,
  HarnessTrialNode,
  ProgramMetadata,
  SweepStatus,
  TrialsView,
  WorldStateSnapshot,
} from "@/lib/sweep-types";
import { diffConfig, fmtNum, fmtValue, type TrialRow, type TrialVerdict } from "./run-view";

const KNOWN_OBJECTIVES = new Set(["balanced", "depth", "annotation", "sav_disambiguation"]);

export const objectiveLabel = (objective: string, as: AutosearchT): string => {
  if (KNOWN_OBJECTIVES.has(objective)) {
    return as(`as.objective.${objective}` as AutosearchKey);
  }
  return objective.replace(/_/g, " ");
};

export const isHarnessV2 = (
  status: Pick<SweepStatus, "harness" | "program_name"> | null | undefined,
  worldState?: WorldStateSnapshot | null,
): boolean => Boolean(worldState || status?.harness === "v2" || status?.program_name);

export const resolveProgramMeta = (
  status: Pick<SweepStatus, "program_metadata"> | null | undefined,
  worldState?: WorldStateSnapshot | null,
  resultsMeta?: ProgramMetadata | null,
): ProgramMetadata | null =>
  worldState?.program_metadata ?? status?.program_metadata ?? resultsMeta ?? null;

export interface EvidenceGroup {
  kind: string;
  count: number;
  records: EvidenceRecord[];
}

const ownCount = (counts: Record<string, number> | undefined, kind: string): number | null => {
  if (!counts || typeof counts !== "object") return null;
  if (!Object.prototype.hasOwnProperty.call(counts, kind)) return null;
  const val = counts[kind];
  return typeof val === "number" && Number.isFinite(val) ? val : null;
};

export const groupEvidenceByKind = (
  records: EvidenceRecord[] | null | undefined,
  countsByKind?: Record<string, number>,
): EvidenceGroup[] => {
  const safeRecords = Array.isArray(records) ? records : [];
  const byKind = new Map<string, EvidenceRecord[]>();
  for (const rec of safeRecords) {
    if (!rec || typeof rec.kind !== "string") continue;
    const bucket = byKind.get(rec.kind) ?? [];
    bucket.push(rec);
    byKind.set(rec.kind, bucket);
  }
  const groups: EvidenceGroup[] = [];
  for (const [kind, list] of byKind.entries()) {
    groups.push({ kind, count: ownCount(countsByKind, kind) ?? list.length, records: list });
  }
  return groups;
};

export interface PayloadEntry {
  key: string;
  value: string;
}

const formatPayloadScalar = (raw: unknown): string | null => {
  if (raw === null || raw === undefined) return null;
  if (typeof raw === "number") return Number.isFinite(raw) ? fmtNum(raw) : null;
  if (typeof raw === "boolean") return raw ? "true" : "false";
  if (typeof raw === "string") {
    const trimmed = raw.trim();
    if (!trimmed) return null;
    return trimmed.length > 64 ? `${trimmed.slice(0, 61)}…` : trimmed;
  }
  if (Array.isArray(raw)) {
    if (raw.length === 0) return null;
    const flat = raw.slice(0, 3).map((item) => fmtValue(item) ?? "").filter(Boolean);
    const suffix = raw.length > 3 ? ` (+${raw.length - 3})` : "";
    return `${flat.join(", ")}${suffix}`;
  }
  const json = JSON.stringify(raw);
  return json.length > 64 ? `${json.slice(0, 61)}…` : json;
};

export const summarizePayload = (
  payload: Record<string, unknown> | null | undefined,
  maxPairs = 4,
): PayloadEntry[] => {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) return [];
  const entries: PayloadEntry[] = [];
  for (const [key, raw] of Object.entries(payload)) {
    if (entries.length >= maxPairs) break;
    const formatted = formatPayloadScalar(raw);
    if (formatted !== null) {
      entries.push({ key, value: formatted });
    }
  }
  return entries;
};

export const orderedDimensions = (
  archive: HarnessArchive | null | undefined,
  metricDimensions?: string[],
): string[] => {
  const seen = new Set<string>();
  const dims: string[] = [];
  const push = (d: string) => {
    if (d && !seen.has(d)) {
      seen.add(d);
      dims.push(d);
    }
  };
  if (Array.isArray(metricDimensions)) {
    for (const d of metricDimensions) push(d);
  }
  if (archive?.elites && typeof archive.elites === "object") {
    for (const d of Object.keys(archive.elites)) push(d);
  }
  if (archive?.scores && typeof archive.scores === "object") {
    for (const d of Object.keys(archive.scores)) push(d);
  }
  return dims;
};

const primaryMetricValue = (metrics: Record<string, number> | null | undefined): number | null => {
  if (!metrics || typeof metrics !== "object") return null;
  for (const key of ["proteoform_pass_count", "prsm_pass_count", "confirmed_sav_count", "primary"]) {
    if (typeof metrics[key] === "number" && Number.isFinite(metrics[key])) {
      return metrics[key];
    }
  }
  const first = Object.values(metrics).find((v) => typeof v === "number" && Number.isFinite(v));
  return first ?? null;
};

const mapServerVerdict = (node: HarnessTrialNode, baselineId: string | null): TrialVerdict => {
  if (baselineId && node.trial_id === baselineId) return "baseline";
  if (node.status === "failed") return "failed";
  if (node.status === "incomparable") return "confounded";
  const kind = node.verdict?.kind;
  if (kind === "adopted") return "resolved_gain";
  if (kind === "screened") return "suggestive_gain";
  if (kind === "incomparable") return "confounded";
  if (kind === "rejected") return "noise";
  return "no_reference";
};

export interface HarnessHeaderMeta {
  programTitle: string | null;
  phase: string | null;
  evidenceCount: number | null;
  showEvidence: boolean;
}

const resolveEvidenceCount = (
  status: SweepStatus | null | undefined,
  worldState: WorldStateSnapshot | null,
  evidence: { total: number } | null,
): number | null => {
  if (evidence) return evidence.total;
  if (worldState && Array.isArray(worldState.evidence)) return worldState.evidence.length;
  return status?.evidence_count ?? null;
};

export const resolveHarnessHeaderMeta = (
  status: SweepStatus | null | undefined,
  worldState: WorldStateSnapshot | null,
  evidence: { total: number } | null,
  resultsMeta?: ProgramMetadata | null,
): HarnessHeaderMeta => {
  const meta = resolveProgramMeta(status, worldState, resultsMeta);
  const programTitle = meta?.title ?? status?.program_name ?? worldState?.program_name ?? null;
  const phase = worldState?.phase || status?.phase || null;
  const evidenceCount = resolveEvidenceCount(status, worldState, evidence);
  const hasCount = evidenceCount != null;
  const showEvidence = hasCount && (evidenceCount > 0 || isHarnessV2(status, worldState));
  return { programTitle, phase, evidenceCount, showEvidence };
};

export interface HarnessStatusView {
  meta: ProgramMetadata | null;
  phaseNames: string[];
  currentPhase: string | null;
  completedPhases: string[];
  archive: HarnessArchive | null;
  incumbentId: string | null;
}

export const resolveHarnessStatusView = (
  status: SweepStatus,
  resultsMeta: ProgramMetadata | null | undefined,
  worldState: WorldStateSnapshot | null,
): HarnessStatusView => {
  const meta = resolveProgramMeta(status, worldState, resultsMeta);
  const archive = worldState?.archive ?? (status.elites ? { elites: status.elites, scores: {} } : null);
  return {
    meta,
    phaseNames: meta?.phase_names ?? [],
    currentPhase: worldState?.phase || status.phase || null,
    completedPhases: worldState?.completed_phases ?? status.completed_phases ?? [],
    archive,
    incumbentId: worldState?.incumbent_id ?? status.incumbent_id ?? null,
  };
};

export interface ResolvedFacetedEvidence {
  show: boolean;
  records: EvidenceRecord[];
  countsByKind: Record<string, number> | undefined;
}

const safeRecords = (list: EvidenceRecord[] | undefined): EvidenceRecord[] | undefined =>
  Array.isArray(list) ? list : undefined;

const hasRecordEntries = (obj: Record<string, unknown> | null | undefined): boolean =>
  Boolean(obj && typeof obj === "object" && Object.keys(obj).length > 0);

export const resolveFacetedEvidence = (
  harnessEvidence: { records: EvidenceRecord[]; counts_by_kind: Record<string, number> } | null | undefined,
  worldState: WorldStateSnapshot | null | undefined,
  trialEvidence: { records?: EvidenceRecord[]; by_kind?: Record<string, number> } | undefined,
  loading: boolean,
): ResolvedFacetedEvidence => {
  const trialRecords = safeRecords(trialEvidence?.records);
  const wsRecords = safeRecords(worldState?.evidence);
  const evRecords = safeRecords(harnessEvidence?.records);
  const hasTrialRecords = (trialRecords?.length ?? 0) > 0;
  const show = Boolean(harnessEvidence || worldState || hasTrialRecords || loading);
  const records = evRecords ?? wsRecords ?? trialRecords ?? [];
  const countsByKind = harnessEvidence?.counts_by_kind ?? trialEvidence?.by_kind;
  return { show, records, countsByKind };
};

export interface OutcomeHarnessView {
  showElites: boolean;
  showEvidence: boolean;
  archive: HarnessArchive | null;
  dims: string[] | undefined;
  records: EvidenceRecord[];
  countsByKind: Record<string, number> | undefined;
  incumbentId: string | null | undefined;
}

const resolveArchiveFallback = (
  worldState: WorldStateSnapshot | null | undefined,
  elites: Record<string, string> | undefined,
): HarnessArchive | null => {
  if (worldState) return worldState.archive;
  return elites ? { elites, scores: {} } : null;
};

export const resolveOutcomeHarnessView = (
  results: { harness?: string | null; elites?: Record<string, string>; program_metadata?: ProgramMetadata | null },
  worldState: WorldStateSnapshot | null | undefined,
  harnessEvidence: { records: EvidenceRecord[]; counts_by_kind: Record<string, number> } | null | undefined,
): OutcomeHarnessView => {
  const records = safeRecords(harnessEvidence?.records) ?? safeRecords(worldState?.evidence) ?? [];
  const archive = resolveArchiveFallback(worldState, results.elites);
  const dims = worldState?.program_metadata?.metric_dimensions ?? results.program_metadata?.metric_dimensions;
  const hasElites = hasRecordEntries(archive?.elites);
  const showEvidence = records.length > 0 || results.harness === "v2" || Boolean(harnessEvidence);
  return {
    showElites: hasElites,
    showEvidence,
    archive,
    dims,
    records,
    countsByKind: harnessEvidence?.counts_by_kind,
    incumbentId: worldState?.incumbent_id,
  };
};

interface HarnessRowContext {
  byId: Map<string, HarnessTrialNode>;
  baselineId: string | null;
  incumbentId: string | null;
}

const resolveTrialFlags = (node: HarnessTrialNode, ctx: HarnessRowContext) => {
  const isIncumbent = ctx.incumbentId !== null && node.trial_id === ctx.incumbentId;
  const becameIncumbent = node.verdict?.kind === "adopted" || isIncumbent;
  const isBaseline = ctx.baselineId !== null && node.trial_id === ctx.baselineId;
  return { isIncumbent, becameIncumbent, isBaseline };
};

const resolveTrialMetrics = (node: HarnessTrialNode, parent: HarnessTrialNode | null) => {
  const pfm = primaryMetricValue(node.metrics);
  const parentPfm = parent ? primaryMetricValue(parent.metrics) : null;
  const delta = pfm !== null && parentPfm !== null ? pfm - parentPfm : null;
  return { pfm, parentPfm, delta };
};

const toHarnessTrialRow = (node: HarnessTrialNode, ctx: HarnessRowContext): TrialRow => {
  const parent = node.parent_id ? ctx.byId.get(node.parent_id) ?? null : null;
  const { pfm, parentPfm, delta } = resolveTrialMetrics(node, parent);
  const flags = resolveTrialFlags(node, ctx);
  const role = flags.isBaseline ? "baseline" : node.phase || "explore";
  const note = node.verdict?.reason ?? node.error ?? "";

  return {
    trialId: node.trial_id,
    cycleId: node.cycle,
    role,
    source: String(node.action?.kind ?? ""),
    block: node.phase || null,
    pfm,
    parentPfm,
    delta,
    changes: parent ? diffConfig(node.config, parent.config) : [],
    paired: null,
    verdict: mapServerVerdict(node, ctx.baselineId),
    reusedTopfd: false,
    ranTopfd: false,
    pfmStd: 0,
    effectiveFdr: null,
    decoyHits: null,
    costSeconds: node.elapsed_s ?? 0,
    becameIncumbent: flags.becameIncumbent,
    isIncumbent: flags.isIncumbent,
    note,
  };
};

const buildHarnessTrialRowsFromNodes = (
  nodes: HarnessTrialNode[],
  baselineId: string | null,
  incumbentId: string | null,
): TrialRow[] => {
  const ctx: HarnessRowContext = {
    byId: new Map(nodes.map((t) => [t.trial_id, t])),
    baselineId,
    incumbentId,
  };
  return nodes.map((node) => toHarnessTrialRow(node, ctx));
};

/**
 * Map server WorldState TrialNodes into TrialRows using server incumbent_id
 * and server TrialNode.verdict as the sole source of truth (no client recomputation).
 */
export const buildHarnessTrialRows = (
  worldState: WorldStateSnapshot,
  fallbackIncumbentId?: string | null,
): TrialRow[] => {
  const trials = Array.isArray(worldState.trials) ? worldState.trials : [];
  return buildHarnessTrialRowsFromNodes(
    trials,
    worldState.baseline_id ?? null,
    worldState.incumbent_id ?? fallbackIncumbentId ?? null,
  );
};

const isHarnessTrialNode = (raw: unknown): raw is HarnessTrialNode =>
  typeof raw === "object"
  && raw !== null
  && typeof (raw as HarnessTrialNode).trial_id === "string"
  && typeof (raw as HarnessTrialNode).cycle === "number";

/** Project v2 trials from WorldState or pending TrialsView without ever using v1 objective rules. */
export const buildHarnessRowsForInput = (
  worldState: WorldStateSnapshot | null | undefined,
  trialsView: TrialsView | null | undefined,
  status: SweepStatus,
): TrialRow[] => {
  if (worldState) {
    return buildHarnessTrialRows(worldState, status.incumbent_id);
  }
  const rawTrials: unknown[] = Array.isArray(trialsView?.trials) ? trialsView.trials : [];
  const nodes = rawTrials.filter(isHarnessTrialNode);
  if (nodes.length === 0) return [];
  return buildHarnessTrialRowsFromNodes(
    nodes,
    status.baseline_id ?? null,
    status.incumbent_id ?? null,
  );
};
