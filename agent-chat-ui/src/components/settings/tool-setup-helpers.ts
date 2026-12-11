import type { ToolSetupKey, ToolSetupT } from "@/i18n/tool-setup";
import { lookupToolLabel, lookupToolLabelIn, type RegistrySnapshot } from "@/lib/tool-registry/registry";
import {
  resolveIntegratedSearchQuantTool,
  resolvePbfTopDownPipelineTools,
} from "@/lib/tool-registry/roles";
import {
  ToolSetupError,
  isSafeHttpUrl,
  lookupSuiteLabel,
  type RestrictedAcquireStrategy,
  type SetupScenarioSpec,
  type ToolTaskStage,
} from "@/lib/tool-registry/setup";

export type ScenarioTextKeys = {
  title: ToolSetupKey;
  desc: ToolSetupKey;
};

export const SCENARIO_KEYS: Record<string, ScenarioTextKeys> = {
  "topdown-default": {
    title: "setup.scenario.topdown-default.title",
    desc: "setup.scenario.topdown-default.desc",
  },
  "topdown-informed": {
    title: "setup.scenario.topdown-informed.title",
    desc: "setup.scenario.topdown-informed.desc",
  },
  "bottomup-open": {
    title: "setup.scenario.bottomup-open.title",
    desc: "setup.scenario.bottomup-open.desc",
  },
  dia: {
    title: "setup.scenario.dia.title",
    desc: "setup.scenario.dia.desc",
  },
  "stats-r": {
    title: "setup.scenario.stats-r.title",
    desc: "setup.scenario.stats-r.desc",
  },
};

const resolveSuiteLabel = (
  suiteId: string,
  suiteLabels?: Readonly<Record<string, string>>,
): string | null => suiteLabels?.[suiteId] ?? lookupSuiteLabel(suiteId);

/** Resolve localized title and description for a setup scenario, interpolating tool labels from `/api/tools`. */
export function resolveScenarioText(
  scenario: SetupScenarioSpec,
  snap: Pick<RegistrySnapshot, "byName" | "tools">,
  t: ToolSetupT,
  suiteLabels?: Readonly<Record<string, string>>,
): { title: string; desc: string | null } {
  if (scenario.id === "topdown-informed") {
    const pbf = resolvePbfTopDownPipelineTools(snap);
    const desc =
      pbf.converter && pbf.feature && pbf.search
        ? t("setup.scenario.topdown-informed.desc", {
            converter: pbf.converter.label,
            feature: pbf.feature.label,
            search: pbf.search.label,
          })
        : t("setup.scenario.topdown-informed.descFallback");
    return { title: t("setup.scenario.topdown-informed.title"), desc };
  }
  const meta = SCENARIO_KEYS[scenario.id];
  if (meta) return { title: t(meta.title), desc: t(meta.desc) };
  if (scenario.id.startsWith("bottomup-")) {
    const suite = resolveSuiteLabel(scenario.id.slice("bottomup-".length), suiteLabels);
    return {
      title: suite
        ? t("setup.scenario.bottomup-academic.title", { suite })
        : t("setup.scenario.bottomup-academic.titleFallback"),
      desc: t("setup.scenario.bottomup-academic.desc"),
    };
  }
  const integrated = resolveIntegratedSearchQuantTool(snap);
  if (scenario.modules.includes("dotnet8") || integrated?.id === scenario.id) {
    const toolId = scenario.restricted[0] ?? scenario.id;
    const tool = integrated?.label ?? lookupToolLabelIn(snap, toolId) ?? toolId;
    return {
      title: t("setup.scenario.dotnet-search.title", { tool }),
      desc: t("setup.scenario.dotnet-search.desc", { tool }),
    };
  }
  return { title: scenario.id, desc: null };
}

export const STAGE_LABEL_KEY: Record<ToolTaskStage, ToolSetupKey> = {
  queued: "setup.task.stage.queued",
  awaiting_user: "setup.task.stage.awaiting_user",
  downloading: "setup.task.stage.downloading",
  verifying: "setup.task.stage.verifying",
  extracting: "setup.task.stage.extracting",
  installing_runtime: "setup.task.stage.installing_runtime",
  reloading: "setup.task.stage.reloading",
  done: "setup.task.stage.done",
  error: "setup.task.stage.error",
  cancelled: "setup.task.stage.cancelled",
};

export const STRATEGY_ACTION_KEY: Record<RestrictedAcquireStrategy, ToolSetupKey> = {
  nesvilab_upgrader: "setup.catalog.action.authDownload",
  direct_license: "setup.catalog.action.directDownload",
  url_or_import: "setup.catalog.action.pasteLink",
  import: "setup.catalog.action.importLink",
};

// Umbrella suite ids referenced by `/api/tools/catalog` that are not individual `/api/tools` entries.
const SUITE_DISPLAY_NAMES: Record<string, string> = {
  msfragger: "MSFragger",
  philosopher: "Philosopher",
};

const MODULE_NAME_KEYS: Record<string, ToolSetupKey> = {
  wine: "setup.module.wine",
  topdown: "setup.module.topdown",
  "raw-converter": "setup.module.raw-converter",
  openms: "setup.module.openms",
  "informed-proteomics": "setup.module.informed-proteomics",
  "bottomup-open": "setup.module.bottomup-open",
  java21: "setup.module.java21",
  dotnet8: "setup.module.dotnet8",
  "stats-r": "setup.module.stats-r",
};

const VENDOR_NAME_KEYS: Record<string, ToolSetupKey> = {
  thermo: "setup.vendor.thermo",
  bruker: "setup.vendor.bruker",
  waters: "setup.vendor.waters",
  sciex: "setup.vendor.sciex",
  shimadzu: "setup.vendor.shimadzu",
  agilent: "setup.vendor.agilent",
};

export const displayToolName = (
  name: string,
  t?: ToolSetupT,
  suiteLabels?: Readonly<Record<string, string>>,
): string => {
  const registryLabel = lookupToolLabel(name);
  if (registryLabel) return registryLabel;
  if (name in SUITE_DISPLAY_NAMES) return SUITE_DISPLAY_NAMES[name];
  if (t && name in MODULE_NAME_KEYS) return t(MODULE_NAME_KEYS[name]);
  if (t && name.endsWith("-open")) {
    const suite = resolveSuiteLabel(name.slice(0, -"-open".length), suiteLabels);
    return suite ? t("setup.module.suite-open", { suite }) : t("setup.module.suite-openFallback");
  }
  return name;
};

export const displayVendorName = (vendorId: string, t: ToolSetupT): string => {
  const key = VENDOR_NAME_KEYS[vendorId.toLowerCase()];
  return key ? t(key) : vendorId;
};

export type ActionableSetupError = {
  code: string | null;
  message: string;
  nextStep: string | null;
  officialUrl: string | null;
  licenseUrl: string | null;
};

export function describeSetupError(err: unknown, t: ToolSetupT): ActionableSetupError {
  if (err instanceof ToolSetupError) {
    if (err.kind === "timeout") {
      return { code: null, message: t("setup.error.timeout"), nextStep: null, officialUrl: null, licenseUrl: null };
    }
    if (err.kind === "network") {
      return { code: null, message: t("setup.error.network"), nextStep: null, officialUrl: null, licenseUrl: null };
    }
    return {
      code: err.errorCode,
      message: err.message || t("setup.error.generic"),
      nextStep: err.nextStep,
      officialUrl: isSafeHttpUrl(err.officialUrl) ? err.officialUrl : null,
      licenseUrl: isSafeHttpUrl(err.licenseUrl) ? err.licenseUrl : null,
    };
  }
  const msg = err instanceof Error && err.message ? err.message : t("setup.error.generic");
  return { code: null, message: msg, nextStep: null, officialUrl: null, licenseUrl: null };
}
