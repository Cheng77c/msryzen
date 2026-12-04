import type { ToolSetupKey, ToolSetupT } from "@/i18n/tool-setup";
import {
  ToolSetupError,
  isSafeHttpUrl,
  type RestrictedAcquireStrategy,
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
  "bottomup-fragpipe": {
    title: "setup.scenario.bottomup-fragpipe.title",
    desc: "setup.scenario.bottomup-fragpipe.desc",
  },
  dia: {
    title: "setup.scenario.dia.title",
    desc: "setup.scenario.dia.desc",
  },
  maxquant: {
    title: "setup.scenario.maxquant.title",
    desc: "setup.scenario.maxquant.desc",
  },
  "stats-r": {
    title: "setup.scenario.stats-r.title",
    desc: "setup.scenario.stats-r.desc",
  },
};

export const STAGE_LABEL_KEY: Record<ToolTaskStage, ToolSetupKey> = {
  queued: "setup.task.stage.queued",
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

const DISPLAY_NAMES: Record<string, string> = {
  msfragger: "MSFragger",
  ionquant: "IonQuant",
  diatracer: "diaTracer",
  diann: "DIA-NN",
  maxquant: "MaxQuant",
  topfd: "TopFD",
  toppic: "TopPIC",
  msconvert: "MSConvert",
  flashdeconv: "FLASHDeconv",
  pbfgen: "PbfGen",
  promex: "ProMex",
  mspathfindert: "MSPathFinderT",
  sage: "Sage",
  philosopher: "Philosopher",
  percolator: "Percolator",
  "decoy-database": "DecoyDatabase",
  easypqp: "EasyPQP",
  "philosopher-database": "Philosopher Database",
  "philosopher-report": "Philosopher Report",
  peptideprophet: "PeptideProphet",
  proteinprophet: "ProteinProphet",
  iprophet: "iProphet",
  abacus: "Abacus",
  freequant: "FreeQuant",
  labelquant: "LabelQuant",
};

const MODULE_NAME_KEYS: Record<string, ToolSetupKey> = {
  wine: "setup.module.wine",
  topdown: "setup.module.topdown",
  "raw-converter": "setup.module.raw-converter",
  openms: "setup.module.openms",
  "informed-proteomics": "setup.module.informed-proteomics",
  "fragpipe-open": "setup.module.fragpipe-open",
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

export const displayToolName = (name: string, t?: ToolSetupT): string => {
  if (name in DISPLAY_NAMES) return DISPLAY_NAMES[name];
  if (t && name in MODULE_NAME_KEYS) return t(MODULE_NAME_KEYS[name]);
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
