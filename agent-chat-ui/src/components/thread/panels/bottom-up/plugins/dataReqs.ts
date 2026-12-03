// Per-tool external-dataset requirements for the Bottom-up panel.
//
// A "data requirement" is an input file that the user must supply via the
// UI before the step can run. Two storage modes:
//
//   tab       — file is one of the tab's datasets (raw_paths / fasta_path) and
//               the backend dag_runner fans it out to root steps as
//               `raw_files`. Used for raw/mzML spectra on msconvert.
//
//   param     — file path is written into a specific param key on the step
//               itself (e.g. msfragger-closed.database_path). The backend
//               consumes it via the step's validated params.
//
// Tools without an entry have no external dataset requirement (they consume
// upstream node outputs only).

import type { TranslationKey } from "@/i18n";
import type { Edge, Step } from "../lib/nodeFromTool";

export type DataReqStorage = "tab" | "param";

export interface DataRequirement {
  key: string;                  // stable id for this requirement within a tool
  labelKey: TranslationKey;     // shown in the inspector & badge tooltip
  storage: DataReqStorage;
  paramKey?: string;            // required when storage === "param"
  exts: readonly string[];      // lowercase extensions, used to filter the picker
  hintKey?: TranslationKey;     // optional one-line explainer
  /** When set, this requirement is satisfied if an upstream ancestor uses
   *  this tool — its output is wired in by the backend
   *  dag_runner (e.g. msfragger's database_path is fed from an upstream
   *  philosopher-database, with no explicit canvas edge). Mirrors
   *  execution plan. A disconnected provider does not count. */
  satisfiedByTool?: string;
}

export const TOOL_DATA_REQS: Record<string, readonly DataRequirement[]> = {
  msconvert: [
    {
      key: "raw",
      labelKey: "req.rawSpectra",
      storage: "tab",
      exts: [".raw", ".mzml", ".mgf", ".d"],
      hintKey: "req.msconvert.raw",
    },
  ],
  "msfragger-closed": [
    {
      key: "fasta",
      labelKey: "req.targetDecoyFasta",
      storage: "param",
      paramKey: "database_path",
      exts: [".fasta", ".fa", ".fas"],
      hintKey: "req.msfragger.fasta",
      satisfiedByTool: "philosopher-database",
    },
  ],
  "philosopher-database": [
    {
      key: "fasta-target",
      labelKey: "req.targetFasta",
      storage: "tab",
      exts: [".fasta", ".fa", ".fas"],
      hintKey: "req.philosopher.fasta",
    },
  ],
  // MaxQuant is a single terminal node that eats raw/mzML directly (not via an
  // msconvert edge) and takes a target-only FASTA as a param — mirror the
  // backend contract (_validate_maxquant_inputs: ≥1 .raw/.d/.mzML + fasta_path).
  // Without these the Inputs tab renders no picker, so a hand-built MaxQuant
  // node could not be given its spectra/FASTA from the canvas.
  maxquant: [
    {
      key: "raw",
      labelKey: "req.rawSpectra",
      storage: "tab",
      exts: [".raw", ".mzml", ".d"],
      hintKey: "req.maxquant.raw",
    },
    {
      key: "fasta",
      labelKey: "req.targetFasta",
      storage: "param",
      paramKey: "fasta_path",
      exts: [".fasta", ".fa", ".fas"],
      hintKey: "req.maxquant.fasta",
    },
  ],
};

export function getStepDataReqs(tool: string): readonly DataRequirement[] {
  return TOOL_DATA_REQS[tool] ?? [];
}

/** True iff a provider tool is a real ancestor of this step. Presence
 * elsewhere on the canvas is insufficient: a disconnected branch must never
 * satisfy a data requirement. */
export function isReqSatisfiedByUpstream(
  req: DataRequirement,
  allSteps: readonly Step[],
  edges: readonly Edge[],
  targetStepId: string,
): boolean {
  if (!req.satisfiedByTool) return false;
  const toolByStep = new Map(allSteps.map((step) => [step.step_id, step.tool]));
  const parents = new Map<string, string[]>();
  for (const edge of edges) {
    parents.set(edge.to, [...(parents.get(edge.to) ?? []), edge.from]);
  }
  const seen = new Set<string>();
  const stack = [...(parents.get(targetStepId) ?? [])];
  while (stack.length > 0) {
    const current = stack.pop()!;
    if (seen.has(current)) continue;
    seen.add(current);
    if (toolByStep.get(current) === req.satisfiedByTool) return true;
    stack.push(...(parents.get(current) ?? []));
  }
  return false;
}
