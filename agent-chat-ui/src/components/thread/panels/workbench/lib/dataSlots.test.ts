// Which step asks the user for which dataset. The files themselves stay on the
// tab (raw_paths / fasta_path / annotation_path); a slot only decides where
// the workbench offers the picker.
import { describe, expect, it } from "vitest";
import dataKinds from "@/generated/data-kinds.json";

import type { RegistryTool } from "@/lib/tool-registry/registry";
import {
  deriveDataRequirements,
  missingRoles,
  roleOfPath,
  slotsForStep,
  SLOTS,
} from "./dataSlots";

function tool(name: string, exts: string[], extra: Partial<RegistryTool> = {}): RegistryTool {
  return {
    name, label: name, summary: "", family: [], version: "1", origin: "builtin",
    available: true, unavailable_reason: null, multi_parent: "single",
    inputs: [{ role: "input", extensions: exts, required: true, multiple: true }],
    outputs: [], ...extra,
  };
}

const TOOLS: Record<string, RegistryTool> = {
  msconvert: tool("msconvert", [".raw", ".wiff", ".d", ".mzML", ".mzXML"], {
    declared_inputs: [
      { role: "spectra", type: "raw", extensions: [".raw"], required: false, from: "nearest", as: null },
      { role: "spectra_mzml", type: "mzml", extensions: [".mzML"], required: false, from: "nearest", as: null },
    ],
    declared_outputs: [{ pattern: "*.mzML", type: "mzml", required: true }],
  }),
  topfd: tool("topfd", [".mzML", ".mzXML"], {
    declared_inputs: [
      { role: "spectra", type: "mzml", extensions: [".mzML"], required: false, from: "nearest", as: null },
    ],
    declared_outputs: [{ pattern: "*_ms2.msalign", type: "msalign.ms2", required: true }],
  }),
  toppic: tool("toppic", [".fasta", ".fa", ".msalign", ".feature"], {
    declared_inputs: [
      { role: "spectra", type: "msalign.ms2", extensions: [".msalign"], required: true, from: "nearest", as: null },
      { role: "database", type: "fasta", extensions: [".fasta", ".fa"], required: true, from: "nearest", as: null },
    ],
  }),
  "philosopher-database": tool("philosopher-database", [".fasta", ".fa"], {
    declared_inputs: [
      { role: "database", type: "fasta", extensions: [".fasta", ".fa"], required: true, from: "nearest", as: null },
    ],
    declared_outputs: [{ pattern: "*-decoys-*.fas", type: "fasta.target_decoy", required: true }],
  }),
  "msfragger-closed": tool("msfragger-closed", [".mzML", ".mzXML"], {
    declared_inputs: [
      { role: "spectra", type: "mzml", extensions: [".mzML"], required: false, from: "nearest", as: null },
      { role: "database", type: "fasta", extensions: [], required: true, from: "nearest", as: "param:database_path" },
    ],
  }),
  maxquant: tool("maxquant", [".raw", ".d", ".mzML"], {
    declared_inputs: [
      { role: "spectra", type: "raw", extensions: [".raw"], required: false, from: "nearest", as: null },
      { role: "database", type: "fasta", extensions: [], required: true, from: "nearest", as: "param:fasta_path" },
    ],
  }),
  percolator: tool("percolator", [".pin", ".tsv"], {
    declared_inputs: [
      { role: "pin", type: "pin", extensions: [".pin"], required: false, from: "nearest", as: null },
    ],
  }),
  tmtintegrator: tool("tmtintegrator", [".tsv"], {
    declared_inputs: [
      { role: "psms", type: "psm_tsv.quant", extensions: [".tsv"], required: true, from: "nearest", as: null },
      { role: "annotation", type: "annotation_tsv", extensions: [], required: true, from: "nearest", as: "param:annotation_file" },
    ],
  }),
  ionquant: tool("ionquant", [".mzML", ".tsv", ".txt"], {
    declared_inputs: [
      { role: "psms", type: "psm_tsv", extensions: [".tsv"], required: true, from: "nearest", as: null },
      { role: "annotation", type: "annotation_tsv", extensions: [], required: false, from: "nearest", as: "param:annotation_file" },
    ],
  }),
  "custom-search": tool("custom-search", [], {
    origin: "user",
    declared_inputs: [
      { role: "spectra", type: "mzml", extensions: [], required: true, from: "nearest", as: null },
      { role: "db", type: "fasta", extensions: [], required: true, from: "nearest", as: "param:db_file" },
    ],
  }),
  "custom-decoy": tool("custom-decoy", [], {
    origin: "user",
    declared_inputs: [
      { role: "db", type: "fasta", extensions: [".fasta"], required: true, from: "nearest", as: null },
    ],
    declared_outputs: [{ pattern: "*.fasta", type: "fasta.target_decoy", required: true }],
  }),
};

const slots = (
  stepId: string,
  steps: { step_id: string; tool: string }[],
  edges: { from: string; to: string }[],
  byName: Record<string, RegistryTool | undefined> = TOOLS,
) => {
  const step = steps.find((s) => s.step_id === stepId)!;
  return slotsForStep(step, byName, steps, edges);
};

describe("deriveDataRequirements", () => {
  it("derives role, extensions, and tab/param storage purely from /api/tools declared_inputs", () => {
    expect(deriveDataRequirements(TOOLS["msfragger-closed"])).toEqual([
      {
        role: "raw",
        storage: "tab",
        exts: [".mzml"],
        required: false,
        slotType: "mzml",
      },
      {
        role: "fasta",
        storage: "param",
        paramKey: "database_path",
        exts: [".fasta", ".fa", ".fas"],
        required: true,
        slotType: "fasta",
      },
    ]);

    expect(deriveDataRequirements(TOOLS["custom-search"])).toEqual([
      {
        role: "raw",
        storage: "tab",
        exts: [".mzml"],
        required: true,
        slotType: "mzml",
      },
      {
        role: "fasta",
        storage: "param",
        paramKey: "db_file",
        exts: [".fasta", ".fa", ".fas"],
        required: true,
        slotType: "fasta",
      },
    ]);

    expect(deriveDataRequirements(undefined)).toEqual([]);
  });
});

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

  it("returns no slots when the tool is absent from the registry (no static fallback)", () => {
    const steps = [{ step_id: "f", tool: "msfragger-closed" }];
    expect(slots("f", steps, [], {})).toEqual([]);
  });

  it("leaves the FASTA to any upstream ancestor declaring a fasta output", () => {
    const steps = [
      { step_id: "d", tool: "philosopher-database" },
      { step_id: "a", tool: "msconvert" },
      { step_id: "f", tool: "msfragger-closed" },
    ];
    const edges = [{ from: "d", to: "f" }, { from: "a", to: "f" }];
    expect(slots("f", steps, edges)).toEqual([]);
    expect(slots("d", steps, edges)).toEqual([{ role: "fasta", required: true }]);

    // Disconnected provider on the canvas does not satisfy the FASTA slot.
    expect(slots("f", steps, [{ from: "a", to: "f" }])).toEqual([
      { role: "fasta", required: true },
    ]);

    // Works generically for any user pack pair declaring fasta.target_decoy -> fasta.
    const userSteps = [
      { step_id: "u1", tool: "custom-decoy" },
      { step_id: "u2", tool: "custom-search" },
    ];
    expect(slots("u2", userSteps, [{ from: "u1", to: "u2" }])).toEqual([]);
    expect(slots("u2", userSteps, [])).toEqual([
      { role: "raw", required: true },
      { role: "fasta", required: true },
    ]);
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

  it("does not count a file the step's own param already names (from declared_inputs as=param:*)", () => {
    const data = { raw: ["/d/a.mzML"], fasta: null, annotation: null };
    const fastaSlots = [{ role: "fasta" as const, required: true }];
    expect(
      missingRoles(
        fastaSlots,
        data,
        { tool: "msfragger-closed", params: { database_path: "/db/target_decoy.fasta" } },
        TOOLS["msfragger-closed"],
      ),
    ).toEqual([]);
    expect(
      missingRoles(
        fastaSlots,
        data,
        { tool: "maxquant", params: { fasta_path: "/db/target.fasta" } },
        TOOLS.maxquant,
      ),
    ).toEqual([]);
    expect(
      missingRoles(
        fastaSlots,
        data,
        { tool: "custom-search", params: { db_file: "/db/custom.fasta" } },
        TOOLS["custom-search"],
      ),
    ).toEqual([]);
    // An empty param, a tool without param storage, or missing tool metadata: still missing.
    expect(
      missingRoles(
        fastaSlots,
        data,
        { tool: "msfragger-closed", params: { database_path: "" } },
        TOOLS["msfragger-closed"],
      ),
    ).toEqual(["fasta"]);
    expect(
      missingRoles(
        fastaSlots,
        data,
        { tool: "toppic", params: { database_path: "/db/x.fasta" } },
        TOOLS.toppic,
      ),
    ).toEqual(["fasta"]);
    expect(missingRoles(fastaSlots, data)).toEqual(["fasta"]);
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
