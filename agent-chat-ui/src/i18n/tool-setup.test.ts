import { afterEach, describe, expect, it, vi } from "vitest";

import { displayToolName, resolveScenarioText } from "@/components/settings/tool-setup-helpers";
import { loadRegistry, resetToolRegistry } from "@/lib/tool-registry/registry";
import { resetSuiteLabels, setSuiteLabels } from "@/lib/tool-registry/setup";
import { toolSetupEn, toolSetupZh } from "./tool-setup";

describe("tool-setup i18n dictionary", () => {
  it("has identical zh and en key sets with non-empty values", () => {
    const zhKeys = Object.keys(toolSetupZh).sort();
    const enKeys = Object.keys(toolSetupEn).sort();
    expect(enKeys).toEqual(zhKeys);
    for (const key of zhKeys) {
      expect(toolSetupZh[key as keyof typeof toolSetupZh].trim(), `zh[${key}]`).not.toBe("");
      expect(toolSetupEn[key as keyof typeof toolSetupEn].trim(), `en[${key}]`).not.toBe("");
    }
  });

  it("does not expose internal backend identifiers in user-facing copy", () => {
    const forbidden = [
      "nesvilab_upgrader",
      "direct_license",
      "url_or_import",
      "scan_directory_for_restricted_tools",
      "tool_setup_card",
      "show_result",
      "edit_workflow",
    ];
    for (const dict of [toolSetupZh, toolSetupEn]) {
      for (const [k, v] of Object.entries(dict)) {
        for (const bad of forbidden) {
          expect(v, `${k} must not contain ${bad}`).not.toContain(bad);
        }
      }
    }
  });

  afterEach(() => {
    resetToolRegistry();
    resetSuiteLabels();
    vi.unstubAllGlobals();
  });

  it("maps registered tools from /api/tools labels and umbrella suites to human-friendly display names", async () => {
    const tools = [
      ["decoy-database", "OpenMS DecoyDatabase"],
      ["easypqp", "EasyPQP"],
      ["philosopher-database", "Philosopher database"],
      ["philosopher-report", "Philosopher report"],
      ["peptideprophet", "PeptideProphet"],
      ["proteinprophet", "ProteinProphet"],
      ["iprophet", "iProphet"],
      ["abacus", "Philosopher abacus"],
      ["freequant", "Philosopher freequant"],
      ["labelquant", "Philosopher labelquant"],
    ].map(([name, label]) => ({
      name,
      label,
      summary: "",
      family: ["bottom-up"],
      version: "1.0",
      origin: "builtin",
      available: true,
      unavailable_reason: null,
      multi_parent: "single",
      inputs: [],
      outputs: [],
    }));
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ rev: "r-setup", tools, invalid: [] }), { status: 200 })),
    );
    await loadRegistry(null, true);

    expect(displayToolName("decoy-database")).toBe("OpenMS DecoyDatabase");
    expect(displayToolName("easypqp")).toBe("EasyPQP");
    expect(displayToolName("philosopher-database")).toBe("Philosopher database");
    expect(displayToolName("philosopher-report")).toBe("Philosopher report");
    expect(displayToolName("peptideprophet")).toBe("PeptideProphet");
    expect(displayToolName("proteinprophet")).toBe("ProteinProphet");
    expect(displayToolName("iprophet")).toBe("iProphet");
    expect(displayToolName("abacus")).toBe("Philosopher abacus");
    expect(displayToolName("freequant")).toBe("Philosopher freequant");
    expect(displayToolName("labelquant")).toBe("Philosopher labelquant");
    expect(displayToolName("msfragger")).toBe("MSFragger");
    expect(displayToolName("philosopher")).toBe("Philosopher");
  });

  it("interpolates external suite labels from catalog suite_labels for scenarios and open modules", () => {
    const makeT = (dict: Record<string, string>) =>
      (key: keyof typeof toolSetupZh, params?: Record<string, string | number>): string => {
        let out = dict[key] ?? String(key);
        if (params) {
          for (const [k, v] of Object.entries(params)) out = out.replaceAll(`{${k}}`, String(v));
        }
        return out;
      };
    const tZh = makeT(toolSetupZh);
    const tEn = makeT(toolSetupEn);
    const emptySnap = { byName: {}, tools: [] };
    const scenario = {
      id: "bottomup-fragpipe",
      modules: ["java21", "fragpipe-open"],
      restricted: ["msfragger"],
      estimated_bytes: 0,
    };

    expect(resolveScenarioText(scenario, emptySnap, tZh).title).toBe(
      toolSetupZh["setup.scenario.bottomup-academic.titleFallback"],
    );
    expect(displayToolName("fragpipe-open", tZh)).toBe(toolSetupZh["setup.module.suite-openFallback"]);

    setSuiteLabels({ fragpipe: "FragPipe" });
    expect(resolveScenarioText(scenario, emptySnap, tZh).title).toBe("FragPipe 学术链路");
    expect(resolveScenarioText(scenario, emptySnap, tEn).title).toBe("FragPipe Academic Pipeline");
    expect(displayToolName("fragpipe-open", tZh)).toBe("FragPipe 开源后处理模块");
    expect(displayToolName("fragpipe-open", tEn)).toBe("FragPipe Open Post-Processing Module");
  });

  it("uses passed suiteLabels prop even when module cache is empty", () => {
    const makeT = (dict: Record<string, string>) =>
      (key: keyof typeof toolSetupZh, params?: Record<string, string | number>): string => {
        let out = dict[key] ?? String(key);
        if (params) {
          for (const [k, v] of Object.entries(params)) out = out.replaceAll(`{${k}}`, String(v));
        }
        return out;
      };
    const tZh = makeT(toolSetupZh);
    const emptySnap = { byName: {}, tools: [] };
    const scenario = {
      id: "bottomup-fragpipe",
      modules: ["java21", "fragpipe-open"],
      restricted: ["msfragger"],
      estimated_bytes: 0,
    };
    resetSuiteLabels();
    expect(resolveScenarioText(scenario, emptySnap, tZh, { fragpipe: "FragPipe" }).title).toBe("FragPipe 学术链路");
    expect(displayToolName("fragpipe-open", tZh, { fragpipe: "FragPipe" })).toBe("FragPipe 开源后处理模块");
  });
});
