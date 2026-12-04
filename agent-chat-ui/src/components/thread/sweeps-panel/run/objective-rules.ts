/** Objective-aware incumbent replacement rules mirroring execute._replaces_incumbent. */
import type { SweepObjective, Trial } from "@/lib/sweep-types";

/** reflect.SUGGESTIVE_P / execute.REPLACE_P — one-sided p for a suggestive change. */
export const SUGGESTIVE_P = 0.25;
const MIN_NAMED_PTM_GAIN = 2;

const namedPtmOf = (t: Trial): number =>
  t.named_ptm_count ?? t.diagnostics?.named_ptm_proteoform_count ?? 0;

const annotationPfmFloor = (basePfm: number): number => {
  const drop = Math.max(1, Math.ceil(Math.round(0.02 * basePfm * 1e9) / 1e9));
  return basePfm - drop;
};

const isPfmSigGain = (t: Trial): boolean => {
  const p = t.paired;
  return !!p && p.ref != null && (p.delta ?? 0) > 0 && (p.p_gain ?? 1) <= SUGGESTIVE_P;
};

const replacesAnnotation = (t: Trial, cur: Trial, base: Trial | null): boolean => {
  const basePfm = base?.pfm ?? cur.pfm!;
  if ((basePfm > 0 && t.pfm! <= 0) || t.pfm! < annotationPfmFloor(basePfm)) return false;
  const diffNamed = namedPtmOf(t) - namedPtmOf(cur);
  if (diffNamed !== 0) return diffNamed > 0;
  return t.pfm! > cur.pfm! && isPfmSigGain(t);
};

const replacesBalanced = (t: Trial, cur: Trial): boolean => {
  if (t.pfm! < cur.pfm!) return false;
  const diffNamed = namedPtmOf(t) - namedPtmOf(cur);
  if (t.pfm! === cur.pfm!) return diffNamed > 0;
  return isPfmSigGain(t) || diffNamed >= MIN_NAMED_PTM_GAIN;
};

/** Mirror of execute._replaces_incumbent for the active run objective. */
export function replacesIncumbent(
  t: Trial,
  cur: Trial | null,
  base: Trial | null,
  objective: SweepObjective,
): boolean {
  if (t.status !== "ok" || t.pfm == null) return false;
  if (!cur || cur.pfm == null || cur.split !== t.split) return true;
  if ((t.note ?? "").includes("suspect")) return false;
  if (objective === "depth") return t.pfm > cur.pfm && isPfmSigGain(t);
  return objective === "annotation"
    ? replacesAnnotation(t, cur, base)
    : replacesBalanced(t, cur);
}
