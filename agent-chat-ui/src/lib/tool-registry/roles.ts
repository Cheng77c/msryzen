// Registry-backed tool role discovery for UI interpolation and stage logic.
//
// Resolves well-known workflow roles from `/api/tools` solely by declared
// `family` tags and typed `declared_inputs` / `declared_outputs`, keeping
// platform UI code free of hardcoded tool identifiers (D6).

import type { RegistrySnapshot, RegistryTool } from "./registry";
import { registryCache } from "./registry";

export type ToolRole = {
  id: string;
  label: string;
};

const inputTypes = (tool: RegistryTool): Set<string> =>
  new Set((tool.declared_inputs ?? []).map((inp) => inp.type));

const outputTypes = (tool: RegistryTool): Set<string> =>
  new Set((tool.declared_outputs ?? []).map((out) => out.type));

const hasFamily = (tool: RegistryTool, ...tags: string[]): boolean =>
  tags.every((tag) => tool.family.includes(tag));

const findRole = (
  snap: Pick<RegistrySnapshot, "tools">,
  predicate: (tool: RegistryTool) => boolean,
): ToolRole | null => {
  const match = snap.tools
    .filter((tool) => tool.origin === "builtin")
    .sort((a, b) => a.name.localeCompare(b.name))
    .find(predicate);
  return match ? { id: match.name, label: match.label || match.name } : null;
};

/** Builtin top-down proteoform search engine consuming MS2 msalign spectra. */
export function resolveTopDownSearchTool(
  snap: Pick<RegistrySnapshot, "tools"> = registryCache,
): ToolRole | null {
  return findRole(
    snap,
    (t) =>
      hasFamily(t, "top-down", "search-engine") &&
      inputTypes(t).has("msalign.ms2") &&
      outputTypes(t).has("proteoform_tsv"),
  );
}

/** Builtin top-down deconvolution tool paired with MS2 msalign/feature search. */
export function resolveTopDownDeconvTool(
  snap: Pick<RegistrySnapshot, "tools"> = registryCache,
): ToolRole | null {
  return findRole(
    snap,
    (t) =>
      hasFamily(t, "top-down", "deconvolution") &&
      outputTypes(t).has("msalign.ms2") &&
      outputTypes(t).has("feature.ms2") &&
      !outputTypes(t).has("mzml"),
  );
}

/** Whether a tool id belongs to the deconvolution family in the registry. */
export function isDeconvTool(
  toolId: string | null | undefined,
  snap: Pick<RegistrySnapshot, "byName" | "tools"> = registryCache,
): boolean {
  if (!toolId) return false;
  const direct = snap.byName[toolId];
  if (direct) return direct.family.includes("deconvolution");
  const lower = toolId.toLowerCase();
  const match = snap.tools.find((t) => t.name.toLowerCase() === lower);
  return match ? match.family.includes("deconvolution") : false;
}

/** Rescoring tool that consumes standalone `.pin` tables without raw spectra. */
export function resolvePinRescoringTool(
  snap: Pick<RegistrySnapshot, "tools"> = registryCache,
): ToolRole | null {
  return findRole(
    snap,
    (t) =>
      hasFamily(t, "rescoring") &&
      inputTypes(t).has("pin") &&
      !inputTypes(t).has("mzml") &&
      !inputTypes(t).has("pepxml"),
  );
}

/** PBF-based top-down pipeline tools (converter, feature finder, search engine). */
export function resolvePbfTopDownPipelineTools(
  snap: Pick<RegistrySnapshot, "tools"> = registryCache,
): { converter: ToolRole | null; feature: ToolRole | null; search: ToolRole | null } {
  return {
    converter: findRole(
      snap,
      (t) => hasFamily(t, "top-down", "convert") && outputTypes(t).has("pbf"),
    ),
    feature: findRole(
      snap,
      (t) => hasFamily(t, "top-down", "feature") && outputTypes(t).has("ms1ft"),
    ),
    search: findRole(
      snap,
      (t) => hasFamily(t, "top-down", "search-engine") && inputTypes(t).has("pbf"),
    ),
  };
}

/** Combined bottom-up search-and-quantification engine. */
export function resolveIntegratedSearchQuantTool(
  snap: Pick<RegistrySnapshot, "tools"> = registryCache,
): ToolRole | null {
  return findRole(snap, (t) => hasFamily(t, "bottom-up", "search-engine", "quant"));
}

/** Deconvolution tools before search engines: the pipeline order. */
export function compareToolPipelineOrder(
  a: string,
  b: string,
  snap: Pick<RegistrySnapshot, "byName"> = registryCache,
): number {
  const rank = (t: string): number => {
    const entry = snap.byName[t];
    if (!entry) return 2;
    if (entry.family.includes("deconvolution")) return 0;
    if (entry.family.includes("search-engine")) return 1;
    return 2;
  };
  return rank(a) - rank(b) || a.localeCompare(b);
}

/** Whether the upstream deconvolution stage was reused (`true`) or rerun (`false`). */
export function resolveDeconvCacheState(
  cached: Record<string, boolean> | undefined,
  snap: Pick<RegistrySnapshot, "byName" | "tools"> = registryCache,
): boolean | undefined {
  if (!cached) return undefined;
  const deconv = resolveTopDownDeconvTool(snap);
  if (deconv && deconv.id in cached) return cached[deconv.id];
  for (const [toolId, hit] of Object.entries(cached)) {
    if (snap.byName[toolId]?.family.includes("deconvolution")) return hit;
  }
  if (snap.tools.length === 0) {
    const values = Object.values(cached);
    return values.length === 1 ? values[0] : undefined;
  }
  return undefined;
}
