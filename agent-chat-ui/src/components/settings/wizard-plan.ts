import {
  collectVendorLicenses,
  isModuleReady,
  type CatalogModuleSpec,
  type ResolvedVendorLicense,
  type RestrictedToolCatalogSpec,
  type ToolsCatalog,
} from "@/lib/tool-registry/setup";

export const isRestrictedUsable = (
  tool: Pick<RestrictedToolCatalogSpec, "installed" | "host_usable" | "host_matched_path">,
): boolean => tool.installed || Boolean(tool.host_usable) || Boolean(tool.host_matched_path);

export type WizardPlan = {
  candidatePendingModules: CatalogModuleSpec[];
  pendingModules: CatalogModuleSpec[];
  requiredByMap: Map<string, string[]>;
  estimatedBytes: number;
  vendorLicenses: ResolvedVendorLicense[];
  selectedRestrictedTools: RestrictedToolCatalogSpec[];
  missingRestrictedTools: RestrictedToolCatalogSpec[];
  hostReusedTools: RestrictedToolCatalogSpec[];
  unadoptedHostMatched: RestrictedToolCatalogSpec[];
};

export const defaultScenarioSelection = (catalog: ToolsCatalog): Set<string> => {
  const hasTopdown = catalog.scenarios.some((s) => s.id === "topdown-default");
  return new Set(hasTopdown ? ["topdown-default"] : []);
};

const collectPendingClosure = (
  byName: ReadonlyMap<string, CatalogModuleSpec>,
  seedNames: readonly string[],
): CatalogModuleSpec[] => {
  const visited = new Set<string>();
  const ordered: CatalogModuleSpec[] = [];

  const visit = (name: string): void => {
    if (visited.has(name)) return;
    visited.add(name);
    const spec = byName.get(name);
    if (!spec || isModuleReady(spec)) return;
    for (const dep of spec.depends) visit(dep);
    ordered.push(spec);
  };

  for (const name of seedNames) visit(name);
  return ordered;
};

const enforcePendingDependencies = (
  candidateNames: ReadonlySet<string>,
  byName: ReadonlyMap<string, CatalogModuleSpec>,
  excludedModules: ReadonlySet<string>,
): Set<string> => {
  const active = new Set<string>();
  const includeWithDeps = (name: string): void => {
    if (active.has(name) || !candidateNames.has(name)) return;
    active.add(name);
    const spec = byName.get(name);
    if (!spec) return;
    for (const dep of spec.depends) includeWithDeps(dep);
  };

  for (const name of candidateNames) {
    if (!excludedModules.has(name)) includeWithDeps(name);
  }
  return active;
};

const buildRequiredByMap = (
  pendingModules: readonly CatalogModuleSpec[],
  activeSet: ReadonlySet<string>,
): Map<string, string[]> => {
  const map = new Map<string, string[]>();
  for (const mod of pendingModules) {
    for (const dep of mod.depends) {
      if (!activeSet.has(dep)) continue;
      const list = map.get(dep) ?? [];
      list.push(mod.name);
      map.set(dep, list);
    }
  }
  return map;
};

export function computeWizardPlan(
  catalog: ToolsCatalog,
  selectedScenarios: ReadonlySet<string>,
  excludedModules: ReadonlySet<string>,
): WizardPlan {
  const byName = new Map(catalog.modules.map((m) => [m.name, m]));
  const seedNames: string[] = [];
  const restrictedNames = new Set<string>();

  for (const sc of catalog.scenarios) {
    if (!selectedScenarios.has(sc.id)) continue;
    if (catalog.managed_install_available) {
      const mods = Array.isArray(sc.missing_modules) ? sc.missing_modules : sc.modules;
      for (const m of mods) seedNames.push(m);
    }
    for (const r of sc.restricted) restrictedNames.add(r);
  }

  const candidatePendingModules = collectPendingClosure(byName, seedNames);
  const candidateNames = new Set(candidatePendingModules.map((m) => m.name));
  const activeSet = enforcePendingDependencies(candidateNames, byName, excludedModules);
  const pendingModules = candidatePendingModules.filter((m) => activeSet.has(m.name));
  const requiredByMap = buildRequiredByMap(pendingModules, activeSet);
  const estimatedBytes = pendingModules.reduce((sum, m) => sum + m.size_bytes, 0);
  const vendorLicenses = collectVendorLicenses(
    catalog.modules,
    pendingModules.map((m) => m.name),
  );

  let selectedRestrictedTools: RestrictedToolCatalogSpec[] = [];
  if (!catalog.managed_install_available) {
    selectedRestrictedTools = catalog.restricted;
  } else if (selectedScenarios.size > 0) {
    selectedRestrictedTools = catalog.restricted.filter((r) => restrictedNames.has(r.name));
  }

  const missingRestrictedTools = selectedRestrictedTools.filter((r) => !isRestrictedUsable(r));
  const unadoptedHostMatched = catalog.restricted.filter(
    (r) => !r.installed && Boolean(r.host_matched_path),
  );
  const hostReusedTools = catalog.restricted.filter(
    (r) => Boolean(r.host_matched_path) || Boolean(r.linked),
  );

  return {
    candidatePendingModules,
    pendingModules,
    requiredByMap,
    estimatedBytes,
    vendorLicenses,
    selectedRestrictedTools,
    missingRestrictedTools,
    hostReusedTools,
    unadoptedHostMatched,
  };
}

export function toggleModuleExclusion(params: {
  prevExcluded: ReadonlySet<string>;
  modName: string;
  checked: boolean;
  modules: readonly CatalogModuleSpec[];
  requiredByMap: ReadonlyMap<string, string[]>;
}): Set<string> {
  const { prevExcluded, modName, checked, modules, requiredByMap } = params;
  const next = new Set(prevExcluded);
  if (!checked) {
    if ((requiredByMap.get(modName) ?? []).length > 0) return next;
    next.add(modName);
    return next;
  }
  const byName = new Map(modules.map((m) => [m.name, m]));
  const stack = [modName];
  const seen = new Set<string>();
  while (stack.length > 0) {
    const cur = stack.pop();
    if (!cur || seen.has(cur)) continue;
    seen.add(cur);
    next.delete(cur);
    const spec = byName.get(cur);
    if (!spec) continue;
    for (const dep of spec.depends) stack.push(dep);
  }
  return next;
}
