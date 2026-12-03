// Which dataset a workbench step asks the user for — data is picked on the
// step that reads it, not in a bar above the canvas. The files stay tab-level
// (raw_paths / fasta_path / annotation_path, which the runner hands to the
// whole graph), so a slot only decides WHERE the picker is offered: every step
// showing the FASTA slot shows the same FASTA.
import dataKinds from "@/generated/data-kinds.json";
import type { TranslationKey } from "@/i18n";
import type { RegistryTool } from "@/lib/tool-registry/registry";
import type { Edge, Step } from "../../bottom-up/lib/nodeFromTool";
import { getStepDataReqs, isReqSatisfiedByUpstream } from "../../bottom-up/plugins/dataReqs";

export type DatasetRole = "raw" | "fasta" | "annotation";
export type StepSlot = { role: DatasetRole; required: boolean };
/** The tab's datasets, read the way submit reads them. */
export type TabDatasets = {
  raw: readonly string[];
  fasta: string | null;
  annotation: string | null;
};

/** The extensions of the kinds filling a slot — read from the data-kinds table
 *  (topdown_agent/schemas/data-kinds.json), never listed here. */
const extsOfRole = (role: DatasetRole): readonly string[] =>
  dataKinds.kinds.filter((k) => k.role === role).flatMap((k) => k.extensions);

export const SLOTS: Record<
  DatasetRole,
  {
    titleKey: TranslationKey;
    exts: readonly string[];
    multi: boolean;
    noteKey: TranslationKey;
  }
> = {
  raw: {
    titleKey: "slot.raw.title",
    exts: extsOfRole("raw"),
    multi: true,
    noteKey: "slot.raw.note",
  },
  fasta: {
    titleKey: "slot.fasta.title",
    exts: extsOfRole("fasta"),
    multi: false,
    noteKey: "slot.fasta.note",
  },
  annotation: {
    // The backend binds the tab's annotation as `annotation_tsv` (.tsv / .txt).
    titleKey: "slot.annotation.title",
    exts: extsOfRole("annotation"),
    multi: false,
    noteKey: "slot.annotation.note",
  },
};

const lower = (exts: readonly string[]) => new Set(exts.map((e) => e.toLowerCase()));
const RAW_EXTS = lower(SLOTS.raw.exts);
const FASTA_EXTS = lower(SLOTS.fasta.exts);
const ANNOTATION_EXTS = lower(SLOTS.annotation.exts);

/** Which of the tab's datasets a file the run read from outside the graph came
 *  from, by extension. null when it is none of them — nothing on the canvas to
 *  compare it against. */
export function roleOfPath(path: string): DatasetRole | null {
  const low = path.toLowerCase();
  const ends = (exts: ReadonlySet<string>) => [...exts].some((e) => low.endsWith(e));
  if (ends(RAW_EXTS)) return "raw";
  if (ends(FASTA_EXTS)) return "fasta";
  if (ends(ANNOTATION_EXTS)) return "annotation";
  return null;
}

/**
 * The slots one step offers.
 *
 * - raw: only a step with no incoming edge (the runner feeds the workflow's
 *   spectra to roots) whose registry inputs or TOOL_DATA_REQS take spectra.
 * - fasta: any step that takes a FASTA, unless TOOL_DATA_REQS says an upstream
 *   tool (philosopher-database) builds it. msfragger-closed declares no FASTA
 *   extension in the registry, so TOOL_DATA_REQS is what finds it.
 * - annotation: a tool declaring an `annotation_tsv` input — the only slot the
 *   runner binds the tab's annotation file to (service/binding.py).
 */
export function slotsForStep(
  step: Pick<Step, "step_id" | "tool">,
  tool: RegistryTool | undefined,
  steps: readonly Step[],
  edges: readonly Edge[],
): StepSlot[] {
  const registryExts = (tool?.inputs ?? []).flatMap((i) =>
    i.extensions.map((e) => e.toLowerCase()),
  );
  const reqs = getStepDataReqs(step.tool);
  const eats = (exts: ReadonlySet<string>) =>
    registryExts.some((e) => exts.has(e)) ||
    reqs.some((r) => r.exts.some((e) => exts.has(e)));

  const slots: StepSlot[] = [];
  const isRoot = !edges.some((e) => e.to === step.step_id);
  if (isRoot && eats(RAW_EXTS)) slots.push({ role: "raw", required: true });

  const fastaFromUpstream = reqs.some(
    (r) =>
      r.exts.some((e) => FASTA_EXTS.has(e)) &&
      isReqSatisfiedByUpstream(r, steps, edges, step.step_id),
  );
  if (eats(FASTA_EXTS) && !fastaFromUpstream) slots.push({ role: "fasta", required: true });

  const annotation = tool?.declared_inputs?.find((i) => i.type === "annotation_tsv");
  if (annotation) slots.push({ role: "annotation", required: annotation.required !== false });
  return slots;
}

export function filesFor(role: DatasetRole, data: TabDatasets): readonly string[] {
  if (role === "raw") return data.raw;
  const path = role === "fasta" ? data.fasta : data.annotation;
  return path ? [path] : [];
}

/** The step's own params already name a file for this role — e.g. a FASTA
 *  written into msfragger-closed's `database_path` (TOOL_DATA_REQS' param
 *  storage) — so the tab need not supply one. */
export function paramSupplies(step: Pick<Step, "tool" | "params">, role: DatasetRole): boolean {
  const exts = role === "fasta" ? FASTA_EXTS : role === "raw" ? RAW_EXTS : null;
  if (!exts) return false;
  return getStepDataReqs(step.tool).some((r) => {
    if (r.storage !== "param" || !r.paramKey || !r.exts.some((e) => exts.has(e))) return false;
    const value = (step.params as Record<string, unknown> | undefined)?.[r.paramKey];
    return typeof value === "string" && value.trim() !== "";
  });
}

/** Required slots neither the tab nor, when given, the step's own params
 *  supply a file for. */
export function missingRoles(
  slots: readonly StepSlot[],
  data: TabDatasets,
  step?: Pick<Step, "tool" | "params">,
): DatasetRole[] {
  return slots
    .filter(
      (s) =>
        s.required &&
        filesFor(s.role, data).length === 0 &&
        !(step && paramSupplies(step, s.role)),
    )
    .map((s) => s.role);
}
