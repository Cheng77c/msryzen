// Which dataset a workbench step asks the user for — data is picked on the
// step that reads it, not in a bar above the canvas. The files stay tab-level
// (raw_paths / fasta_path / annotation_path, which the runner hands to the
// whole graph), so a slot only decides WHERE the picker is offered: every step
// showing the FASTA slot shows the same FASTA.
import dataKinds from "@/generated/data-kinds.json";
import type { TranslationKey } from "@/i18n";
import { satisfies } from "@/lib/tool-registry/artifact-types";
import type { RegistryTool } from "@/lib/tool-registry/registry";
import type { Edge, Step } from "../../bottom-up/lib/nodeFromTool";

export type DatasetRole = "raw" | "fasta" | "annotation";
export type StepSlot = { role: DatasetRole; required: boolean };
export type DataReqStorage = "tab" | "param";

export type DerivedDataRequirement = {
  role: DatasetRole;
  storage: DataReqStorage;
  paramKey?: string;
  exts: readonly string[];
  required: boolean;
  slotType: string;
};

/** The tab's datasets, read the way submit reads them. */
export type TabDatasets = {
  raw: readonly string[];
  fasta: string | null;
  annotation: string | null;
};

type DeclaredInput = NonNullable<RegistryTool["declared_inputs"]>[number];

const PARAM_PREFIX = "param:";
const ALL_ROLES: readonly DatasetRole[] = ["raw", "fasta", "annotation"];

/** The extensions of the kinds filling a slot — read from the data-kinds table
 *  (topdown_agent/schemas/data-kinds.json), never listed here. */
const extsOfRole = (role: DatasetRole): readonly string[] =>
  dataKinds.kinds.filter((k) => k.role === role).flatMap((k) => k.extensions);

const kindsOfRole = (role: DatasetRole): ReadonlySet<string> =>
  new Set(dataKinds.kinds.filter((k) => k.role === role).map((k) => k.kind));

const EXTS_BY_KIND: ReadonlyMap<string, readonly string[]> = new Map(
  dataKinds.kinds.map((k) => [k.kind, k.extensions.map((e) => e.toLowerCase())]),
);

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

const ROLE_KINDS: Record<DatasetRole, ReadonlySet<string>> = {
  raw: kindsOfRole("raw"),
  fasta: kindsOfRole("fasta"),
  annotation: kindsOfRole("annotation"),
};

const ROLE_EXTS: Record<DatasetRole, ReadonlySet<string>> = {
  raw: RAW_EXTS,
  fasta: FASTA_EXTS,
  annotation: ANNOTATION_EXTS,
};

const paramKeyOfSlot = (slot: DeclaredInput): string | null => {
  if (typeof slot.as !== "string" || !slot.as.startsWith(PARAM_PREFIX)) return null;
  const key = slot.as.slice(PARAM_PREFIX.length).trim();
  return key || null;
};

const slotMatchesRole = (slot: DeclaredInput, role: DatasetRole): boolean => {
  for (const kind of ROLE_KINDS[role]) {
    if (satisfies(slot.type, kind)) return true;
  }
  // Annotation shares `.tsv`/`.txt` with general tabular outputs, so match by type only.
  if (role === "annotation") return false;
  const exts = ROLE_EXTS[role];
  return (slot.extensions ?? []).some((e) => exts.has(e.toLowerCase()));
};

const roleOfDeclaredSlot = (slot: DeclaredInput): DatasetRole | null => {
  for (const role of ALL_ROLES) {
    if (slotMatchesRole(slot, role)) return role;
  }
  return null;
};

const extsForDeclaredSlot = (slot: DeclaredInput, role: DatasetRole): readonly string[] => {
  if ((slot.extensions ?? []).length > 0) {
    return slot.extensions!.map((e) => e.toLowerCase());
  }
  const byExact = EXTS_BY_KIND.get(slot.type);
  if (byExact && byExact.length > 0) return byExact;
  for (const kind of ROLE_KINDS[role]) {
    if (satisfies(slot.type, kind)) {
      const exts = EXTS_BY_KIND.get(kind);
      if (exts && exts.length > 0) return exts;
    }
  }
  return SLOTS[role].exts.map((e) => e.toLowerCase());
};

/** Derive external dataset requirements (role, extensions, tab/param storage)
 *  exclusively from `/api/tools` input slot declarations. */
export function deriveDataRequirements(
  tool: RegistryTool | undefined,
): DerivedDataRequirement[] {
  if (!tool) return [];
  const declared = tool.declared_inputs ?? [];
  if (declared.length > 0) {
    const out: DerivedDataRequirement[] = [];
    for (const slot of declared) {
      const role = roleOfDeclaredSlot(slot);
      if (!role) continue;
      const paramKey = paramKeyOfSlot(slot);
      out.push({
        role,
        storage: paramKey ? "param" : "tab",
        ...(paramKey ? { paramKey } : {}),
        exts: extsForDeclaredSlot(slot, role),
        required: slot.required !== false,
        slotType: slot.type,
      });
    }
    return out;
  }

  // Fallback for tools without manifest-v2 `declared_inputs` (only `inputs` extensions).
  const regExts = (tool.inputs ?? []).flatMap((i) => i.extensions.map((e) => e.toLowerCase()));
  const out: DerivedDataRequirement[] = [];
  for (const role of ["raw", "fasta"] as const) {
    const matched = regExts.filter((e) => ROLE_EXTS[role].has(e));
    if (matched.length > 0) {
      out.push({
        role,
        storage: "tab",
        exts: [...new Set(matched)],
        required: true,
        slotType: role,
      });
    }
  }
  return out;
}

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

const slotAcceptsOutput = (outputType: string, slot: DeclaredInput): boolean =>
  satisfies(outputType, slot.type) &&
  !(slot.reject_types ?? []).some((bad) => satisfies(outputType, bad));

function ancestorStepIds(edges: readonly Edge[], targetStepId: string): string[] {
  const parents = new Map<string, string[]>();
  for (const edge of edges) {
    const list = parents.get(edge.to) ?? [];
    list.push(edge.from);
    parents.set(edge.to, list);
  }
  const seen = new Set<string>();
  const stack = [...(parents.get(targetStepId) ?? [])];
  while (stack.length > 0) {
    const current = stack.pop()!;
    if (seen.has(current)) continue;
    seen.add(current);
    stack.push(...(parents.get(current) ?? []));
  }
  return [...seen];
}

function collectAncestorTools(
  steps: readonly Step[],
  edges: readonly Edge[],
  targetStepId: string,
  byName: Readonly<Record<string, RegistryTool | undefined>>,
): RegistryTool[] {
  const toolByStep = new Map(steps.map((s) => [s.step_id, s.tool]));
  const out: RegistryTool[] = [];
  for (const id of ancestorStepIds(edges, targetStepId)) {
    const name = toolByStep.get(id);
    const reg = name ? byName[name] : undefined;
    if (reg) out.push(reg);
  }
  return out;
}

const isSlotSatisfiedByAncestors = (
  slot: DeclaredInput,
  ancestors: readonly RegistryTool[],
): boolean => {
  if (slot.from === "workflow") return false;
  return ancestors.some((anc) =>
    (anc.declared_outputs ?? []).some((o) => slotAcceptsOutput(o.type, slot)),
  );
};

/**
 * The slots one step offers, derived solely from `/api/tools` declarations.
 *
 * - raw: only a step with no incoming edge (the runner feeds the workflow's
 *   spectra to roots) whose declared inputs accept spectra.
 * - fasta: any step declaring a FASTA input, unless an upstream ancestor
 *   declares a compatible FASTA output.
 * - annotation: a tool declaring an `annotation_tsv` input (unless satisfied
 *   by an upstream ancestor).
 */
export function slotsForStep(
  step: Pick<Step, "step_id" | "tool">,
  byName: Readonly<Record<string, RegistryTool | undefined>>,
  steps: readonly Step[],
  edges: readonly Edge[],
): StepSlot[] {
  const tool = byName[step.tool];
  if (!tool) return [];

  const slots: StepSlot[] = [];
  const isRoot = !edges.some((e) => e.to === step.step_id);
  const declared = tool.declared_inputs ?? [];

  if (declared.length > 0) {
    const ancestors = collectAncestorTools(steps, edges, step.step_id, byName);
    if (isRoot && declared.some((s) => slotMatchesRole(s, "raw"))) {
      slots.push({ role: "raw", required: true });
    }
    const fastaSlots = declared.filter((s) => slotMatchesRole(s, "fasta"));
    if (
      fastaSlots.length > 0 &&
      !fastaSlots.some((s) => isSlotSatisfiedByAncestors(s, ancestors))
    ) {
      slots.push({ role: "fasta", required: fastaSlots.some((s) => s.required !== false) });
    }
    const annSlots = declared.filter((s) => slotMatchesRole(s, "annotation"));
    if (
      annSlots.length > 0 &&
      !annSlots.some((s) => isSlotSatisfiedByAncestors(s, ancestors))
    ) {
      slots.push({ role: "annotation", required: annSlots.some((s) => s.required !== false) });
    }
    return slots;
  }

  // Fallback for tools without manifest-v2 `declared_inputs` (only `inputs` extensions).
  const reqs = deriveDataRequirements(tool);
  if (isRoot && reqs.some((r) => r.role === "raw")) slots.push({ role: "raw", required: true });
  if (reqs.some((r) => r.role === "fasta")) slots.push({ role: "fasta", required: true });
  return slots;
}

export function filesFor(role: DatasetRole, data: TabDatasets): readonly string[] {
  if (role === "raw") return data.raw;
  const path = role === "fasta" ? data.fasta : data.annotation;
  return path ? [path] : [];
}

/** The step's own params already name a file for this role (from a declared
 *  input slot with `as: "param:<key>"`), so the tab need not supply one. */
export function paramSupplies(
  step: Pick<Step, "tool" | "params">,
  role: DatasetRole,
  tool: RegistryTool | undefined,
): boolean {
  const params = step.params as Record<string, unknown> | undefined;
  if (!params || !tool) return false;
  return deriveDataRequirements(tool).some((r) => {
    if (r.role !== role || r.storage !== "param" || !r.paramKey) return false;
    const value = params[r.paramKey];
    return typeof value === "string" && value.trim() !== "";
  });
}

/** Required slots neither the tab nor, when given, the step's own params
 *  supply a file for. */
export function missingRoles(
  slots: readonly StepSlot[],
  data: TabDatasets,
  step?: Pick<Step, "tool" | "params">,
  tool?: RegistryTool,
): DatasetRole[] {
  return slots
    .filter(
      (s) =>
        s.required &&
        filesFor(s.role, data).length === 0 &&
        !(step && paramSupplies(step, s.role, tool)),
    )
    .map((s) => s.role);
}
