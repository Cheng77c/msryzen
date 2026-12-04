// Pure resolution helpers mapping requested tools/modules in tool_setup_card
// against authoritative live backend catalog, task, and registry state.

import type { RegistryTool } from "@/lib/tool-registry/registry";
import {
  isTaskActive,
  resolveModuleClosureList,
  type CatalogModuleSpec,
  type RestrictedToolCatalogSpec,
  type ToolTaskSnapshot,
  type ToolsCatalog,
} from "@/lib/tool-registry/setup";
import { supplyKind } from "@/lib/tool-registry/supply";

export type CardItemStatus = "ready" | "missing" | "installing" | "failed" | "unknown";

export type ResolvedModuleItem = {
  id: string;
  spec: CatalogModuleSpec | null;
  status: CardItemStatus;
  activeTask: ToolTaskSnapshot | null;
  failedTask: ToolTaskSnapshot | null;
};

export type ResolvedToolItem = {
  id: string;
  restricted: RestrictedToolCatalogSpec | null;
  providerModule: CatalogModuleSpec | null;
  registryTool: RegistryTool | null;
  status: CardItemStatus;
  activeTask: ToolTaskSnapshot | null;
  failedTask: ToolTaskSnapshot | null;
};

export type ResolvedCardState = {
  modules: ResolvedModuleItem[];
  tools: ResolvedToolItem[];
  relevantTasks: ToolTaskSnapshot[];
  allReady: boolean;
};

export const dedupeNames = (values: readonly string[] | undefined): string[] => {
  if (!values || values.length === 0) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of values) {
    const trimmed = raw.trim();
    if (!trimmed) continue;
    const key = trimmed.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(trimmed);
  }
  return out;
};

const taskTargets = (task: ToolTaskSnapshot, name: string): boolean => {
  const needle = name.toLowerCase();
  return task.targets.some((target) => target.toLowerCase() === needle);
};

const findTasksForTarget = (
  tasks: readonly ToolTaskSnapshot[],
  targetName: string,
): { activeTask: ToolTaskSnapshot | null; failedTask: ToolTaskSnapshot | null } => {
  let activeTask: ToolTaskSnapshot | null = null;
  let failedTask: ToolTaskSnapshot | null = null;
  for (const task of tasks) {
    if (!taskTargets(task, targetName)) continue;
    if (!activeTask && isTaskActive(task)) activeTask = task;
    if (!failedTask && task.status === "failed") failedTask = task;
  }
  return { activeTask, failedTask };
};

const statusFromPresence = (
  installed: boolean,
  activeTask: ToolTaskSnapshot | null,
  failedTask: ToolTaskSnapshot | null,
): CardItemStatus => {
  if (installed) return "ready";
  if (activeTask) return "installing";
  if (failedTask) return "failed";
  return "missing";
};

const isRegistryToolReady = (tool: RegistryTool): boolean =>
  tool.available === true && supplyKind(tool) === "ok";

const hasConflictingBrokenRegistry = (
  spec: CatalogModuleSpec,
  registryTools: readonly RegistryTool[],
): boolean => {
  const names = new Set<string>([
    spec.name.toLowerCase(),
    ...spec.tools.map((entry) => entry.name.toLowerCase()),
  ]);
  return registryTools.some(
    (entry) => names.has(entry.name.toLowerCase()) && !isRegistryToolReady(entry),
  );
};

const isModuleSatisfied = (
  spec: CatalogModuleSpec,
  registryTools: readonly RegistryTool[],
): boolean =>
  spec.installed ||
  (Boolean(spec.satisfied_by_host) && !hasConflictingBrokenRegistry(spec, registryTools));

const resolveModuleItem = (
  id: string,
  catalog: ToolsCatalog,
  tasks: readonly ToolTaskSnapshot[],
  registryTools: readonly RegistryTool[],
): ResolvedModuleItem => {
  const lower = id.toLowerCase();
  const spec = catalog.modules.find((m) => m.name.toLowerCase() === lower) ?? null;
  const targetName = spec?.name ?? id;
  const { activeTask, failedTask } = findTasksForTarget(tasks, targetName);
  if (!spec) {
    return { id, spec: null, status: "unknown", activeTask, failedTask };
  }
  return {
    id,
    spec,
    status: statusFromPresence(isModuleSatisfied(spec, registryTools), activeTask, failedTask),
    activeTask,
    failedTask,
  };
};

const findProviderModule = (
  catalog: ToolsCatalog,
  toolLower: string,
): CatalogModuleSpec | null => {
  for (const mod of catalog.modules) {
    if (mod.tools.some((entry) => entry.name.toLowerCase() === toolLower)) {
      return mod;
    }
  }
  return null;
};

const restrictedMatches = (spec: RestrictedToolCatalogSpec, lower: string): boolean =>
  spec.name.toLowerCase() === lower ||
  (spec.bound_tools ?? []).some((bound) => bound.toLowerCase() === lower);

const findRegistryTool = (
  registryTools: readonly RegistryTool[],
  lower: string,
  restricted: RestrictedToolCatalogSpec | null,
): RegistryTool | null => {
  const exact = registryTools.find((entry) => entry.name.toLowerCase() === lower);
  if (exact) return exact;
  if (!restricted) return null;
  const aliases = new Set<string>([
    restricted.name.toLowerCase(),
    ...(restricted.bound_tools ?? []).map((bound) => bound.toLowerCase()),
  ]);
  return registryTools.find((entry) => aliases.has(entry.name.toLowerCase())) ?? null;
};

const isRestrictedSatisfied = (
  restricted: RestrictedToolCatalogSpec,
  registryTool: RegistryTool | null,
): boolean => (registryTool !== null ? isRegistryToolReady(registryTool) : restricted.installed);

const resolveToolItem = (
  id: string,
  catalog: ToolsCatalog,
  tasks: readonly ToolTaskSnapshot[],
  registryTools: readonly RegistryTool[],
): ResolvedToolItem => {
  const lower = id.toLowerCase();
  const restricted = catalog.restricted.find((r) => restrictedMatches(r, lower)) ?? null;
  const providerModule = restricted ? null : findProviderModule(catalog, lower);
  const registryTool = findRegistryTool(registryTools, lower, restricted);
  const taskKey = restricted?.name ?? providerModule?.name ?? id;
  const { activeTask, failedTask } = findTasksForTarget(tasks, taskKey);

  if (restricted) {
    const ready = isRestrictedSatisfied(restricted, registryTool);
    return {
      id,
      restricted,
      providerModule: null,
      registryTool,
      status: statusFromPresence(ready, activeTask, failedTask),
      activeTask,
      failedTask,
    };
  }
  if (providerModule) {
    const ready =
      registryTool !== null
        ? isRegistryToolReady(registryTool)
        : isModuleSatisfied(providerModule, registryTools);
    return {
      id,
      restricted: null,
      providerModule,
      registryTool,
      status: statusFromPresence(ready, activeTask, failedTask),
      activeTask,
      failedTask,
    };
  }
  if (registryTool) {
    const ready = isRegistryToolReady(registryTool);
    return {
      id,
      restricted: null,
      providerModule: null,
      registryTool,
      status: statusFromPresence(ready, activeTask, failedTask),
      activeTask,
      failedTask,
    };
  }
  return {
    id,
    restricted: null,
    providerModule: null,
    registryTool: null,
    status: "unknown",
    activeTask,
    failedTask,
  };
};

const collectRelevantTargets = (
  catalog: ToolsCatalog,
  modules: readonly ResolvedModuleItem[],
  tools: readonly ResolvedToolItem[],
): Set<string> => {
  const targets = new Set<string>();
  const moduleSeeds: string[] = [];
  for (const item of modules) {
    targets.add((item.spec?.name ?? item.id).toLowerCase());
    if (item.spec) moduleSeeds.push(item.spec.name);
  }
  for (const item of tools) {
    targets.add(item.id.toLowerCase());
    if (item.restricted) {
      targets.add(item.restricted.name.toLowerCase());
      moduleSeeds.push(...item.restricted.requires);
    }
    if (item.providerModule) {
      targets.add(item.providerModule.name.toLowerCase());
      moduleSeeds.push(item.providerModule.name);
    }
  }
  for (const dep of resolveModuleClosureList(catalog.modules, moduleSeeds)) {
    targets.add(dep.name.toLowerCase());
  }
  return targets;
};

export type ResolveCardArgs = {
  catalog: ToolsCatalog;
  tasks: readonly ToolTaskSnapshot[];
  registryTools: readonly RegistryTool[];
  requestedModules?: readonly string[];
  requestedTools?: readonly string[];
};

export function resolveCardState(args: ResolveCardArgs): ResolvedCardState {
  const { catalog, tasks, registryTools, requestedModules, requestedTools } = args;
  const modIds = dedupeNames(requestedModules);
  const toolIds = dedupeNames(requestedTools);

  if (modIds.length > 0 || toolIds.length > 0) {
    const modules = modIds.map((id) => resolveModuleItem(id, catalog, tasks, registryTools));
    const tools = toolIds.map((id) => resolveToolItem(id, catalog, tasks, registryTools));
    const targets = collectRelevantTargets(catalog, modules, tools);
    const relevantTasks = tasks.filter((task) =>
      task.targets.some((target) => targets.has(target.toLowerCase())),
    );
    const allReady =
      modules.every((item) => item.status === "ready") &&
      tools.every((item) => item.status === "ready");
    return { modules, tools, relevantTasks, allReady };
  }

  const missingMods = catalog.managed_install_available
    ? catalog.modules
        .filter((m) => !isModuleSatisfied(m, registryTools))
        .map((m) => resolveModuleItem(m.name, catalog, tasks, registryTools))
    : [];
  const missingTools = catalog.restricted
    .filter((r) => !isRestrictedSatisfied(r, findRegistryTool(registryTools, r.name.toLowerCase(), r)))
    .map((r) => resolveToolItem(r.name, catalog, tasks, registryTools));
  const catalogItemCount =
    (catalog.managed_install_available ? catalog.modules.length : 0) + catalog.restricted.length;
  const allReady = catalogItemCount > 0 && missingMods.length === 0 && missingTools.length === 0;
  return {
    modules: missingMods,
    tools: missingTools,
    relevantTasks: [...tasks],
    allReady,
  };
}
