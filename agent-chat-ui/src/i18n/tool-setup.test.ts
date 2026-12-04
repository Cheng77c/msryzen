import { describe, expect, it } from "vitest";

import { displayToolName } from "@/components/settings/tool-setup-helpers";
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

  it("maps secondary split-module tools to human-friendly display names", () => {
    expect(displayToolName("decoy-database")).toBe("DecoyDatabase");
    expect(displayToolName("easypqp")).toBe("EasyPQP");
    expect(displayToolName("philosopher-database")).toBe("Philosopher Database");
    expect(displayToolName("philosopher-report")).toBe("Philosopher Report");
    expect(displayToolName("peptideprophet")).toBe("PeptideProphet");
    expect(displayToolName("proteinprophet")).toBe("ProteinProphet");
    expect(displayToolName("iprophet")).toBe("iProphet");
    expect(displayToolName("abacus")).toBe("Abacus");
    expect(displayToolName("freequant")).toBe("FreeQuant");
    expect(displayToolName("labelquant")).toBe("LabelQuant");
  });
});
