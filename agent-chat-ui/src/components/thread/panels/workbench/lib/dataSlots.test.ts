// Which step asks the user for which dataset. The files themselves stay on the
// tab (raw_paths / fasta_path / annotation_path); a slot only decides where
// the workbench offers the picker.
import { describe, expect, it } from "vitest";
import dataKinds from "@/generated/data-kinds.json";

import type { RegistryTool } from "@/lib/tool-registry/registry";
import { missingRoles, roleOfPath, slotsForStep, SLOTS } from "./dataSlots";

function tool(name: string, exts: string[], extra: Partial<RegistryTool> = {}): RegistryTool {
  return {
    name, label: name, summary: "", family: [], version: "1", origin: "builtin",
    available: true, unavailable_reason: null, multi_parent: "single",
    inputs: [{ role: "input", extensions: exts, required: true, multiple: true }],
    outputs: [], ...extra,
  };
}

const TOOLS: Record<string, RegistryTool> = {
  msconvert: tool("msconvert", [".raw", ".wiff", ".d", ".mzML", ".mzXML"]),
  topfd: tool("topfd", [".mzML", ".mzXML"]),
  toppic: tool("toppic", [".fasta", ".fa", ".msalign", ".feature"]),
  // The registry lists only its spectra; the FASTA need comes from TOOL_DATA_REQS.
  "msfragger-closed": tool("msfragger-closed", [".mzML", ".mzXML"]),
  percolator: tool("percolator", [".pin", ".tsv"]),
  tmtintegrator: tool("tmtintegrator", [".tsv"], {
    declared_inputs: [
      { role: "psms", type: "psm_tsv.quant", required: true },
      { role: "annotation", type: "annotation_tsv", required: true },
    ],
  }),
  ionquant: tool("ionquant", [".mzML", ".tsv", ".txt"], {
    declared_inputs: [{ role: "annotation", type: "annotation_tsv", required: false }],
  }),
};

const slots = (
  stepId: string,
  steps: { step_id: string; tool: string }[],
  edges: { from: string; to: string }[],
  byName: Record<string, RegistryTool | undefined> = TOOLS,
) => {
  const step = steps.find((s) => s.step_id === stepId)!;
  return slotsForStep(step, byName[step.tool], steps, edges);
};

describe("slotsForStep", () => {
  it("asks only a step with no upstream for spectra", () => {
    const steps = [
      { step_id: "a", tool: "msconvert" },
      { step_id: "b", tool: "topfd" },
    ];
    const edges = [{ from: "a", to: "b" }];
    expect(slots("a", steps, edges)).toEqual([{ role: "raw", required: true }]);
    expect(slots("b", steps, edges)).toEqual([]);
  });

  it("asks a search step for the FASTA wherever it sits", () => {
    const steps = [
      { step_id: "a", tool: "msconvert" },
      { step_id: "f", tool: "msfragger-closed" },
      { step_id: "t", tool: "toppic" },
    ];
    const edges = [{ from: "a", to: "f" }, { from: "a", to: "t" }];
    expect(slots("f", steps, edges)).toEqual([{ role: "fasta", required: true }]);
    expect(slots("t", steps, edges)).toEqual([{ role: "fasta", required: true }]);
  });

  it("falls back to TOOL_DATA_REQS when the registry has not answered", () => {
    const steps = [{ step_id: "f", tool: "msfragger-closed" }];
    expect(slots("f", steps, [], {})).toEqual([{ role: "fasta", required: true }]);
  });

  it("leaves the FASTA to an upstream philosopher-database", () => {
    const steps = [
      { step_id: "d", tool: "philosopher-database" },
      { step_id: "a", tool: "msconvert" },
      { step_id: "f", tool: "msfragger-closed" },
    ];
    const edges = [{ from: "d", to: "f" }, { from: "a", to: "f" }];
    expect(slots("f", steps, edges)).toEqual([]);
    expect(slots("d", steps, edges)).toEqual([{ role: "fasta", required: true }]);
  });

  it("asks the quant tools that bind an annotation_tsv slot for one", () => {
    const steps = [
      { step_id: "p", tool: "percolator" },
      { step_id: "t", tool: "tmtintegrator" },
      { step_id: "i", tool: "ionquant" },
    ];
    const edges = [{ from: "p", to: "t" }, { from: "p", to: "i" }];
    expect(slots("t", steps, edges)).toEqual([{ role: "annotation", required: true }]);
    // IonQuant only needs it for TMT, so it is offered but optional.
    expect(slots("i", steps, edges)).toEqual([{ role: "annotation", required: false }]);
    expect(slots("p", steps, edges)).toEqual([]);
  });
});

describe("missingRoles", () => {
  it("counts only required slots the tab has no file for", () => {
    const data = { raw: ["/d/a.raw"], fasta: null, annotation: null };
    expect(
      missingRoles(
        [
          { role: "raw", required: true },
          { role: "fasta", required: true },
          { role: "annotation", required: false },
        ],
        data,
      ),
    ).toEqual(["fasta"]);
  });

  it("does not count a FASTA the step's own param already names", () => {
    const data = { raw: ["/d/a.mzML"], fasta: null, annotation: null };
    const slots = [{ role: "fasta" as const, required: true }];
    expect(
      missingRoles(slots, data, {
        tool: "msfragger-closed",
        params: { database_path: "/db/target_decoy.fasta" },
      }),
    ).toEqual([]);
    // An empty param, a param of another tool, or no step: still missing.
    expect(
      missingRoles(slots, data, { tool: "msfragger-closed", params: { database_path: "" } }),
    ).toEqual(["fasta"]);
    expect(
      missingRoles(slots, data, { tool: "toppic", params: { database_path: "/db/x.fasta" } }),
    ).toEqual(["fasta"]);
    expect(missingRoles(slots, data)).toEqual(["fasta"]);
  });
});

describe("data slots follow the data-kinds table (P3-C1)", () => {
  const kinds = dataKinds.kinds;
  const roles = ["raw", "fasta", "annotation"] as const;

  it("each slot offers exactly the extensions of the kinds that fill it", () => {
    for (const role of roles) {
      const want = kinds.filter((k) => k.role === role).flatMap((k) => k.extensions);
      expect([...SLOTS[role].exts].sort()).toEqual([...want].sort());
      expect(want.length).toBeGreaterThan(0);
    }
  });

  it("every extension of a slotted kind is recognised as that role, in any case", () => {
    for (const k of kinds.filter((k) => k.role)) {
      for (const e of k.extensions) {
        expect(roleOfPath(`/data/样本一${e}`)).toBe(k.role);
        expect(roleOfPath(`/data/SAMPLE${e.toUpperCase()}`)).toBe(k.role);
      }
    }
  });

  it("a kind with no slot is not offered by any slot", () => {
    const offered = new Set(roles.flatMap((r) => SLOTS[r].exts.map((e) => e.toLowerCase())));
    for (const k of kinds.filter((k) => !k.role)) {
      for (const e of k.extensions) expect(offered.has(e.toLowerCase())).toBe(false);
    }
  });
});
