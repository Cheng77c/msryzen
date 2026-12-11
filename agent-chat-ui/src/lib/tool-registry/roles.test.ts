import { describe, expect, it } from "vitest";

import { interpolate, translate } from "@/i18n";
import { autosearchEn, autosearchZh, type AutosearchT } from "@/i18n/autosearch";
import { toolSetupEn, toolSetupZh, type ToolSetupT } from "@/i18n/tool-setup";
import { formatAutosearchMode } from "@/components/thread/sweeps-panel/run/format";
import { resolveScenarioText } from "@/components/settings/tool-setup-helpers";
import type { RegistrySnapshot, RegistryTool } from "./registry";
import {
  compareToolPipelineOrder,
  isDeconvTool,
  resolveDeconvCacheState,
  resolveIntegratedSearchQuantTool,
  resolvePbfTopDownPipelineTools,
  resolvePinRescoringTool,
  resolveTopDownDeconvTool,
  resolveTopDownSearchTool,
} from "./roles";

function mkTool(
  name: string,
  label: string,
  family: string[],
  declaredInputs: string[] = [],
  declaredOutputs: string[] = [],
  origin: RegistryTool["origin"] = "builtin",
): RegistryTool {
  return {
    name,
    label,
    summary: "",
    family,
    version: "1.0",
    origin,
    available: true,
    unavailable_reason: null,
    multi_parent: "single",
    inputs: [],
    outputs: [],
    declared_inputs: declaredInputs.map((type, i) => ({ role: `in${i}`, type })),
    declared_outputs: declaredOutputs.map((type, i) => ({ pattern: `*.out${i}`, type })),
  };
}

const REGISTRY_TOOLS: RegistryTool[] = [
  mkTool("toppic", "TopPIC", ["top-down", "search-engine"], ["fasta", "feature.ms2", "msalign.ms2"], ["file", "proteoform_tsv", "prsm_tsv"]),
  mkTool("topfd", "TopFD", ["top-down", "deconvolution"], ["mzml", "mzxml"], ["feature.ms1", "feature.ms2", "file", "msalign.ms1", "msalign.ms2"]),
  mkTool("flashdeconv", "FlashDeconv", ["top-down", "deconvolution"], ["mzml"], ["feature.ms1", "feature.ms2", "msalign.ms1", "msalign.ms2", "mzml", "tsv"]),
  mkTool("percolator", "Percolator", ["bottom-up", "rescoring"], ["pin", "tsv"], ["percolator_tsv"]),
  mkTool("msbooster", "MSBooster", ["bottom-up", "rescoring"], ["fragger_params", "mzml", "mzxml", "pin"], ["pin"]),
  mkTool("pbfgen", "PbfGen", ["top-down", "convert"], ["mzml", "raw"], ["pbf"]),
  mkTool("promex", "ProMex", ["top-down", "feature"], ["mzml", "pbf", "raw"], ["file", "image", "ms1ft"]),
  mkTool("mspathfindert", "MSPathFinderT", ["top-down", "search-engine"], ["fasta", "ms1ft", "mzml", "pbf", "raw"], ["ic_tsv", "mzid"]),
  mkTool("maxquant", "MaxQuant", ["bottom-up", "search-engine", "quant"], ["bruker_d", "fasta", "mzml", "raw"], ["maxquant_txt"]),
];

const SNAP: Pick<RegistrySnapshot, "byName" | "tools"> = {
  tools: REGISTRY_TOOLS,
  byName: Object.fromEntries(REGISTRY_TOOLS.map((t) => [t.name, t])),
};

describe("tool-registry role discovery", () => {
  it("resolves top-down search, deconvolution, PIN rescoring, PBF pipeline, and integrated search/quant roles from /api/tools", () => {
    expect(resolveTopDownSearchTool(SNAP)).toEqual({ id: "toppic", label: "TopPIC" });
    expect(resolveTopDownDeconvTool(SNAP)).toEqual({ id: "topfd", label: "TopFD" });
    expect(isDeconvTool("topfd", SNAP)).toBe(true);
    expect(isDeconvTool("flashdeconv", SNAP)).toBe(true);
    expect(isDeconvTool("toppic", SNAP)).toBe(false);
    expect(resolvePinRescoringTool(SNAP)).toEqual({ id: "percolator", label: "Percolator" });
    expect(resolvePbfTopDownPipelineTools(SNAP)).toEqual({
      converter: { id: "pbfgen", label: "PbfGen" },
      feature: { id: "promex", label: "ProMex" },
      search: { id: "mspathfindert", label: "MSPathFinderT" },
    });
    expect(resolveIntegratedSearchQuantTool(SNAP)).toEqual({ id: "maxquant", label: "MaxQuant" });
  });

  it("ignores user and workspace packs when builtin tools are absent", () => {
    const nonBuiltin: RegistryTool[] = [
      mkTool("custom-search", "CustomSearch", ["top-down", "search-engine"], ["msalign.ms2"], ["proteoform_tsv"], "user"),
      mkTool("custom-deconv", "CustomDeconv", ["top-down", "deconvolution"], ["mzml"], ["msalign.ms2", "feature.ms2"], "workspace"),
      mkTool("custom-pin", "CustomPin", ["bottom-up", "rescoring"], ["pin"], ["percolator_tsv"], "user"),
      mkTool("custom-pbf", "CustomPbf", ["top-down", "convert"], ["raw"], ["pbf"], "workspace"),
      mkTool("custom-feat", "CustomFeat", ["top-down", "feature"], ["pbf"], ["ms1ft"], "user"),
      mkTool("custom-pbf-search", "CustomPbfSearch", ["top-down", "search-engine"], ["pbf"], ["ic_tsv"], "workspace"),
      mkTool("custom-sq", "CustomSQ", ["bottom-up", "search-engine", "quant"], ["fasta"], ["maxquant_txt"], "user"),
    ];
    const snap = {
      tools: nonBuiltin,
      byName: Object.fromEntries(nonBuiltin.map((t) => [t.name, t])),
    };

    expect(resolveTopDownSearchTool(snap)).toBeNull();
    expect(resolveTopDownDeconvTool(snap)).toBeNull();
    expect(resolvePinRescoringTool(snap)).toBeNull();
    expect(resolvePbfTopDownPipelineTools(snap)).toEqual({
      converter: null,
      feature: null,
      search: null,
    });
    expect(resolveIntegratedSearchQuantTool(snap)).toBeNull();
  });

  it("orders deconvolution tools ahead of search engines regardless of alphabetical name", () => {
    const tools: RegistryTool[] = [
      mkTool("z_deconv", "ZDeconv", ["top-down", "deconvolution"]),
      mkTool("a_search", "ASearch", ["top-down", "search-engine"]),
    ];
    const snap = { tools, byName: Object.fromEntries(tools.map((t) => [t.name, t])) };

    expect(["a_search", "z_deconv"].sort((a, b) => compareToolPipelineOrder(a, b, snap))).toEqual([
      "z_deconv",
      "a_search",
    ]);
  });

  it("does not misclassify a single non-deconv cached entry when the registry is loaded", () => {
    expect(resolveDeconvCacheState({ topfd: true }, SNAP)).toBe(true);
    expect(resolveDeconvCacheState({ topfd: false }, SNAP)).toBe(false);
    expect(resolveDeconvCacheState({ flashdeconv: true }, SNAP)).toBe(true);
    expect(resolveDeconvCacheState({ toppic: false }, SNAP)).toBeUndefined();
    expect(resolveDeconvCacheState({ toppic: true }, SNAP)).toBeUndefined();

    const empty = { tools: [], byName: {} };
    expect(resolveDeconvCacheState({ topfd: true }, empty)).toBe(true);
    expect(resolveDeconvCacheState({ topfd: false }, empty)).toBe(false);
    expect(resolveDeconvCacheState({ topfd: true, toppic: false }, empty)).toBeUndefined();
  });
});

const makeAutosearchT = (lang: "zh" | "en"): AutosearchT => {
  const dict = lang === "en" ? autosearchEn : autosearchZh;
  return (key, params) => interpolate(dict[key], params);
};

const makeToolSetupT = (lang: "zh" | "en"): ToolSetupT => {
  const dict = lang === "en" ? toolSetupEn : toolSetupZh;
  return (key, params) => interpolate(dict[key], params);
};

describe("dynamic i18n interpolation preserves exact UI copy", () => {
  const search = resolveTopDownSearchTool(SNAP)!.label;
  const deconv = resolveTopDownDeconvTool(SNAP)!.label;
  const pinTool = resolvePinRescoringTool(SNAP)!.label;

  it("matches original Chinese copy across workbench, sweep, autosearch, and setup", () => {
    const asZh = makeAutosearchT("zh");
    const setupZh = makeToolSetupT("zh");

    expect(translate("zh", "inputRole.pin", { tool: pinTool })).toBe("Percolator 输入");
    expect(translate("zh", "template.group.migrated", { suite: "FragPipe" })).toBe("FragPipe 迁移");
    expect(translate("zh", "sweep.file.featureHint", { search })).toBe("留空时自动尝试同名 .feature;找不到则不传给 TopPIC。");
    expect(translate("zh", "sweep.file.mzmlHint", { deconv })).toBe("只需这个 + FASTA;基线由默认 TopFD 参数在循环内反卷积得到。");
    expect(translate("zh", "sweep.mode.search", { search })).toBe("仅 TopPIC");
    expect(translate("zh", "sweep.mode.searchNote", { search })).toBe("在固定反卷积 (.msalign) 上搜索 TopPIC 参数。");
    expect(translate("zh", "sweep.mode.deconv", { deconv })).toBe("仅 TopFD");
    expect(translate("zh", "sweep.mode.deconvNote", { deconv, search })).toBe(
      "只调反卷积参数,TopPIC 固定为默认参数打分。同一组 TopFD 参数只反卷积一次,之后复用。",
    );
    expect(translate("zh", "sweep.mode.joint", { deconv, search })).toBe("联合 TopFD + TopPIC");
    expect(translate("zh", "sweep.mode.jointNote", { deconv, search })).toBe(
      "两级交替调:先调便宜的 TopPIC,停滞后再换 TopFD;每轮只动一级,另一级固定在当前最优。同一组 TopFD 参数只反卷积一次。",
    );

    expect(formatAutosearchMode("toppic", SNAP, asZh)).toBe("仅调 TopPIC");
    expect(formatAutosearchMode("topfd", SNAP, asZh)).toBe("仅调 TopFD");
    expect(formatAutosearchMode("joint", SNAP, asZh)).toBe("联合调参 · TopFD + TopPIC");
    expect(asZh("as.trust.suspect", { n: 2, deconv })).toBe("2 次 TopFD 改动的增益伴随同位素错配比例上升，未予采信。");
    expect(asZh("as.trial.ranDeconv", { deconv })).toBe("重新运行了 TopFD");
    expect(asZh("as.trial.inertWhy", { deconv })).toBe("TopFD 输出与上一配置完全相同，该参数在此数据上不起作用。");
    expect(asZh("as.stream.baselineDeconvShort", { deconv })).toBe("默认 TopFD 反卷积");
    expect(asZh("as.steer.placeholderN", { n: 3, deconv })).toBe("引导第 3 轮，例如：停止调整 num_shift，改试 TopFD 的信噪比");

    expect(
      resolveScenarioText({ id: "topdown-informed", modules: [], restricted: [], estimated_bytes: 0 }, SNAP, setupZh),
    ).toEqual({
      title: "自上而下蛋白质组学（Informed-Proteomics）",
      desc: "基于 PbfGen、ProMex 与 MSPathFinderT 的 Top-down 分析链路。",
    });
    expect(
      resolveScenarioText({ id: "maxquant", modules: ["dotnet8"], restricted: ["maxquant"], estimated_bytes: 0 }, SNAP, setupZh),
    ).toEqual({
      title: "MaxQuant 分析链路",
      desc: "基于 .NET 运行时的 MaxQuant 搜库与定量流程。",
    });
  });

  it("matches original English copy across workbench, sweep, autosearch, and setup", () => {
    const asEn = makeAutosearchT("en");
    const setupEn = makeToolSetupT("en");

    expect(translate("en", "inputRole.pin", { tool: pinTool })).toBe("Percolator input");
    expect(translate("en", "template.group.migrated", { suite: "FragPipe" })).toBe("FragPipe migration");
    expect(translate("en", "sweep.file.featureHint", { search })).toBe(
      "Left empty, a .feature file of the same name is tried; if there is none, nothing is passed to TopPIC.",
    );
    expect(translate("en", "sweep.file.mzmlHint", { deconv })).toBe(
      "Only this plus a FASTA; the baseline is deconvoluted in the loop with the default TopFD parameters.",
    );
    expect(translate("en", "sweep.mode.search", { search })).toBe("TopPIC only");
    expect(translate("en", "sweep.mode.searchNote", { search })).toBe(
      "Searches TopPIC parameters over a fixed deconvolution (.msalign).",
    );
    expect(translate("en", "sweep.mode.deconv", { deconv })).toBe("TopFD only");
    expect(translate("en", "sweep.mode.deconvNote", { deconv, search })).toBe(
      "Tunes the deconvolution only; TopPIC scores it at default parameters. Each TopFD configuration is deconvoluted once and reused.",
    );
    expect(translate("en", "sweep.mode.joint", { deconv, search })).toBe("Joint TopFD + TopPIC");
    expect(translate("en", "sweep.mode.jointNote", { deconv, search })).toBe(
      "Alternates between the two stages: the cheap TopPIC first, TopFD once TopPIC stalls; each round moves one stage with the other held at the incumbent. Each TopFD configuration is deconvoluted once.",
    );

    expect(formatAutosearchMode("toppic", SNAP, asEn)).toBe("TopPIC only");
    expect(formatAutosearchMode("topfd", SNAP, asEn)).toBe("TopFD only");
    expect(formatAutosearchMode("joint", SNAP, asEn)).toBe("Joint · TopFD + TopPIC");
    expect(asEn("as.trust.suspect", { n: 2, deconv })).toBe(
      "2 TopFD gain(s) came with more isotope errors and were not trusted.",
    );
    expect(asEn("as.trial.ranDeconv", { deconv })).toBe("TopFD rerun");
    expect(asEn("as.trial.inertWhy", { deconv })).toBe(
      "TopFD output was identical to the parent's: the knob had no effect on this data.",
    );
    expect(asEn("as.stream.baselineDeconvShort", { deconv })).toBe("default TopFD deconvolution");
    expect(asEn("as.steer.placeholderN", { n: 3, deconv })).toBe(
      "Steer round 3, e.g. stop varying num_shift; try TopFD S/N",
    );

    expect(
      resolveScenarioText({ id: "topdown-informed", modules: [], restricted: [], estimated_bytes: 0 }, SNAP, setupEn),
    ).toEqual({
      title: "Top-Down Proteomics (Informed-Proteomics)",
      desc: "Top-down analysis pipeline powered by PbfGen, ProMex, and MSPathFinderT.",
    });
    expect(
      resolveScenarioText({ id: "maxquant", modules: ["dotnet8"], restricted: ["maxquant"], estimated_bytes: 0 }, SNAP, setupEn),
    ).toEqual({
      title: "MaxQuant Pipeline",
      desc: "MaxQuant search and quantification backed by the .NET runtime.",
    });
  });
});
