import { describe, expect, it } from "vitest";

import type { ArtifactTypeTable } from "@/lib/tool-registry/artifact-types";
import type { RegistryTool } from "@/lib/tool-registry/registry";
import { translate, type Translator } from "@/i18n";
import {
  canConnect,
  describeConnectionRejection,
  wouldCreateCycle,
} from "./typeCompat";

const t: Translator = (key, params) => translate("zh", key, params);

/** Real manifest declarations (`/api/tools` -> declared_inputs / declared_outputs),
 *  kept locked to service/specs.py TOOL_SPECS by tests/service/test_connection_rules.py. */
type DeclInput = [string, string, boolean, string[]];
type Decl = { out: string[]; in: DeclInput[] };

// DECLARED_START
const DECLARED: Record<string, Decl> = {
  "abacus": { "out": ["combined_tsv.peptide", "combined_tsv.protein", "tsv"], "in": [["peptides", "pepxml.interact", false, []], ["proteins", "protxml", false, []], ["psms", "psm_tsv", true, []]] },
  "crystalc": { "out": ["pepxml"], "in": [["database", "fasta", true, []], ["psms", "pepxml", true, []], ["spectra", "mzml", true, []]] },
  "decoy-database": { "out": ["fasta.target_decoy"], "in": [["database", "fasta", true, []]] },
  "diann": { "out": ["diann_pg_matrix", "diann_report", "file", "tsv"], "in": [["library", "speclib_tsv", false, []], ["spectra", "mzml", false, []], ["spectra_bruker_d", "bruker_d", false, []], ["spectra_mzxml", "mzxml", false, []], ["spectra_raw", "raw", false, []]] },
  "diatracer": { "out": ["mzml"], "in": [["spectra", "bruker_d", true, []]] },
  "diaumpire": { "out": ["mzml"], "in": [["spectra", "mzml", false, []], ["spectra_mzxml", "mzxml", false, []]] },
  "easypqp": { "out": ["speclib_tsv"], "in": [["pepxml", "pepxml", false, []], ["pepxml_xml", "file", false, []], ["psms", "psm_tsv", true, []], ["spectra", "mzml", false, []], ["spectra_mzxml", "mzxml", false, []]] },
  "flashdeconv": { "out": ["feature.ms1", "feature.ms2", "msalign.ms1", "msalign.ms2", "mzml", "tsv"], "in": [["spectra", "mzml", true, []]] },
  "freequant": { "out": ["ion_tsv", "peptide_tsv", "psm_tsv.quant"], "in": [["psms", "psm_tsv", true, []], ["spectra", "mzml", false, []], ["spectra_bruker_d", "bruker_d", false, []], ["spectra_mzxml", "mzxml", false, []], ["spectra_raw", "raw", false, []]] },
  "ionquant": { "out": ["combined_tsv", "file", "ion_tsv", "peptide_tsv", "protein_tsv", "psm_tsv.quant"], "in": [["annotation", "annotation_tsv", false, []], ["glyco_masses", "file", false, []], ["psms", "psm_tsv", true, []], ["spectra", "mzml", false, []], ["spectra_mzxml", "mzxml", false, []]] },
  "iprophet": { "out": ["pepxml.interact"], "in": [["psms", "pepxml.interact", true, []]] },
  "labelquant": { "out": ["ion_tsv", "peptide_tsv", "psm_tsv.quant"], "in": [["psms", "psm_tsv", true, []], ["spectra", "mzml", false, []], ["spectra_bruker_d", "bruker_d", false, []], ["spectra_mzxml", "mzxml", false, []], ["spectra_raw", "raw", false, []]] },
  "maxquant": { "out": ["maxquant_txt", "maxquant_txt.evidence", "maxquant_txt.protein_groups"], "in": [["database", "fasta", true, ["fasta.target_decoy"]], ["spectra", "raw", false, []], ["spectra_bruker_d", "bruker_d", false, []], ["spectra_mzml", "mzml", false, []]] },
  "msbooster": { "out": ["pin"], "in": [["fragger_params", "fragger_params", true, []], ["pin", "pin", true, []], ["spectra", "mzml", false, []], ["spectra_mzxml", "mzxml", false, []]] },
  "msconvert": { "out": ["file", "mgf", "mzml", "mzxml"], "in": [["spectra", "raw", false, []], ["spectra_bruker_d", "bruker_d", false, []], ["spectra_mzml", "mzml", false, []], ["spectra_mzxml", "mzxml", false, []], ["spectra_wiff", "wiff", false, []]] },
  "msfragger-closed": { "out": ["fragger_params", "pepxml", "pin"], "in": [["database", "fasta", true, []], ["spectra", "mzml", false, []], ["spectra_mzxml", "mzxml", false, []]] },
  "mspathfindert": { "out": ["ic_tsv", "mzid"], "in": [["database", "fasta", true, []], ["feature", "ms1ft", false, []], ["spectra", "pbf", false, []], ["spectra_mzml", "mzml", false, []], ["spectra_raw", "raw", false, []]] },
  "opair": { "out": ["psm_tsv"], "in": [["psms", "psm_tsv", true, []], ["spectra", "mzml", false, []], ["spectra_mzxml", "mzxml", false, []]] },
  "pbfgen": { "out": ["pbf"], "in": [["spectra", "raw", false, []], ["spectra_mzml", "mzml", false, []]] },
  "peptideprophet": { "out": ["pepxml.interact"], "in": [["database", "fasta", true, []], ["psms", "pepxml", true, []]] },
  "percolator": { "out": ["percolator_tsv"], "in": [["pin", "pin", false, []], ["pin_tsv", "tsv", false, []]] },
  "percolator-to-pepxml": { "out": ["pepxml.interact"], "in": [["pepxml", "pepxml", true, []], ["percolator_psms", "percolator_tsv", true, []], ["pin", "pin", true, []], ["spectra", "mzml", true, []]] },
  "philosopher-database": { "out": ["fasta.target_decoy"], "in": [["database", "fasta", true, []]] },
  "philosopher-report": { "out": ["file", "ion_tsv", "peptide_tsv", "protein_tsv", "psm_tsv"], "in": [["database", "fasta", true, []], ["psms", "pepxml", true, []]] },
  "promex": { "out": ["file", "image", "ms1ft"], "in": [["spectra", "pbf", false, []], ["spectra_mzml", "mzml", false, []], ["spectra_raw", "raw", false, []]] },
  "proteinprophet": { "out": ["protxml"], "in": [["psms", "pepxml.interact", true, []]] },
  "ptmprophet": { "out": ["pepxml.mod"], "in": [["psms", "pepxml.interact", true, []], ["spectra", "mzml", false, []], ["spectra_mzxml", "mzxml", false, []]] },
  "ptmshepherd": { "out": ["file", "psm_tsv", "ptmshepherd_tsv"], "in": [["psms", "psm_tsv", true, []], ["spectra", "mzml", true, []]] },
  "sage": { "out": ["json", "psm_tsv.sage"], "in": [["database", "fasta", true, []], ["spectra", "mzml", true, []]] },
  "tmtintegrator": { "out": ["tmt_abundance_tsv", "tsv"], "in": [["annotation", "annotation_tsv", true, []], ["psms", "psm_tsv.quant", true, []]] },
  "topfd": { "out": ["feature.ms1", "feature.ms2", "file", "msalign.ms1", "msalign.ms2"], "in": [["spectra", "mzml", false, []], ["spectra_mzxml", "mzxml", false, []]] },
  "toppic": { "out": ["file", "proteoform_tsv", "prsm_tsv"], "in": [["database", "fasta", true, []], ["feature", "feature.ms2", false, []], ["spectra", "msalign.ms2", true, []]] },
};
// DECLARED_END

function tool(name: string, decl?: Decl): RegistryTool {
  return {
    name, label: `L:${name}`, summary: "", family: [], version: "1",
    origin: "builtin", available: true, unavailable_reason: null,
    multi_parent: "single", inputs: [], outputs: [],
    ...(decl
      ? {
          declared_outputs: decl.out.map((type) => ({ pattern: `*.${type}`, type })),
          declared_inputs: decl.in.map(([role, type, required, rejectTypes]) => ({
            role,
            type,
            required,
            ...(rejectTypes.length > 0 ? { reject_types: rejectTypes } : {}),
          })),
        }
      : {}),
  };
}

const BY_NAME: Record<string, RegistryTool> = {
  ...Object.fromEntries(
    Object.entries(DECLARED).map(([name, decl]) => [name, tool(name, decl)]),
  ),
  "ws-demo": tool("ws-demo"),
};

const TYPES: ArtifactTypeTable = Object.fromEntries(
  [
    ...new Set(
      Object.values(DECLARED).flatMap((d) => [
        ...d.out,
        ...d.in.flatMap(([, ty, , rej]) => [ty, ...rej]),
      ]),
    ),
  ].map((id) => [
    id,
    {
      id,
      parent: id.includes(".") ? id.slice(0, id.lastIndexOf(".")) : null,
      extensions: [],
      description: "",
    },
  ]),
);

// Shared parity matrix read by tests/service/test_connection_rules.py so
// backend binding.can_connect and frontend canConnect stay locked together.
// PARITY_CASES_START
const PARITY_CASES: ReadonlyArray<[string, string, boolean]> = [
  ["msconvert", "msfragger-closed", true],
  ["msconvert", "topfd", true],
  ["topfd", "toppic", true],
  ["philosopher-database", "msfragger-closed", true],
  ["peptideprophet", "philosopher-report", true],
  ["percolator-to-pepxml", "philosopher-report", true],
  ["ptmprophet", "philosopher-report", true],
  ["peptideprophet", "crystalc", true],
  ["easypqp", "diann", true],
  ["msconvert", "ionquant", true],
  ["philosopher-report", "ionquant", true],
  ["ionquant", "tmtintegrator", true],
  ["freequant", "tmtintegrator", true],
  ["labelquant", "tmtintegrator", true],
  ["ionquant", "abacus", true],
  ["peptideprophet", "abacus", true],
  ["proteinprophet", "abacus", true],
  ["sage", "ionquant", true],
  ["msconvert", "maxquant", true],
  ["philosopher-report", "tmtintegrator", false],
  ["opair", "tmtintegrator", false],
  ["philosopher-database", "maxquant", false],
  ["decoy-database", "maxquant", false],
  ["msfragger-closed", "ptmprophet", false],
  ["msconvert", "tmtintegrator", false],
  ["msconvert", "abacus", false],
  ["diann", "philosopher-database", false],
  ["proteinprophet", "philosopher-report", false],
  ["proteinprophet", "ionquant", false],
  ["abacus", "tmtintegrator", false],
  ["toppic", "topfd", false],
  ["maxquant", "ionquant", false],
  ["nope", "msfragger-closed", false],
  ["msconvert", "nope", false],
];
// PARITY_CASES_END

describe("canConnect — declared output filling a declared slot", () => {
  it("msconvert -> topfd on mzml", () => {
    expect(canConnect("msconvert", "topfd", BY_NAME, TYPES, t)).toEqual({
      ok: true,
      via: { output_type: "mzml", slot: "spectra" },
    });
  });

  it("topfd -> toppic feeds required spectra and optional feature slots", () => {
    const verdict = canConnect("topfd", "toppic", BY_NAME, TYPES, t);
    expect(verdict.ok).toBe(true);
    expect([
      { output_type: "msalign.ms2", slot: "spectra" },
      { output_type: "feature.ms2", slot: "feature" },
    ]).toContainEqual(verdict.via);
  });

  it("subtype satisfies parent type (pepxml.interact -> pepxml, fasta.target_decoy -> fasta)", () => {
    expect(canConnect("peptideprophet", "philosopher-report", BY_NAME, TYPES, t)).toEqual({
      ok: true,
      via: { output_type: "pepxml.interact", slot: "psms" },
    });
    expect(canConnect("philosopher-database", "msfragger-closed", BY_NAME, TYPES, t)).toEqual({
      ok: true,
      via: { output_type: "fasta.target_decoy", slot: "database" },
    });
  });

  it("freequant -> tmtintegrator on psm_tsv.quant", () => {
    expect(canConnect("freequant", "tmtintegrator", BY_NAME, TYPES, t)).toEqual({
      ok: true,
      via: { output_type: "psm_tsv.quant", slot: "psms" },
    });
  });

  it("optional input slot alone allows connection", () => {
    expect(canConnect("easypqp", "diann", BY_NAME, TYPES, t)).toEqual({
      ok: true,
      via: { output_type: "speclib_tsv", slot: "library" },
    });
  });

  it("multi-parent merge targets accept every type-compatible upstream", () => {
    expect(canConnect("msconvert", "percolator-to-pepxml", BY_NAME, TYPES, t).ok).toBe(true);
    expect(canConnect("msfragger-closed", "percolator-to-pepxml", BY_NAME, TYPES, t).ok).toBe(true);
    expect(canConnect("percolator", "percolator-to-pepxml", BY_NAME, TYPES, t).ok).toBe(true);
    expect(canConnect("msconvert", "ionquant", BY_NAME, TYPES, t).ok).toBe(true);
    expect(canConnect("philosopher-report", "ionquant", BY_NAME, TYPES, t).ok).toBe(true);
    expect(canConnect("proteinprophet", "ionquant", BY_NAME, TYPES, t).ok).toBe(false);
  });

  it("works even when the artifact type table is empty (satisfies is pure string logic)", () => {
    expect(canConnect("msconvert", "topfd", BY_NAME, {}, t).ok).toBe(true);
    expect(canConnect("toppic", "topfd", BY_NAME, {}, t).ok).toBe(false);
  });
});

describe("canConnect — refusals and missing declarations", () => {
  it("toppic -> topfd is refused, naming both sides' types", () => {
    const verdict = canConnect("toppic", "topfd", BY_NAME, TYPES, t);
    expect(verdict.ok).toBe(false);
    expect(verdict.reason).toContain("prsm_tsv");
    expect(verdict.reason).toContain("proteoform_tsv");
    expect(verdict.reason).toContain("mzml");
    expect(verdict.reason).toContain("mzxml");
  });

  it("refinement only goes one way: plain psm_tsv cannot fill psm_tsv.quant", () => {
    expect(canConnect("philosopher-report", "tmtintegrator", BY_NAME, TYPES, t).ok).toBe(false);
    expect(canConnect("opair", "tmtintegrator", BY_NAME, TYPES, t).ok).toBe(false);
    expect(canConnect("msfragger-closed", "ptmprophet", BY_NAME, TYPES, t).ok).toBe(false);
  });

  it("reject_types blocks decoy FASTA producers from feeding maxquant", () => {
    expect(canConnect("philosopher-database", "maxquant", BY_NAME, TYPES, t).ok).toBe(false);
    expect(canConnect("decoy-database", "maxquant", BY_NAME, TYPES, t).ok).toBe(false);
  });

  it("rejects unknown or undeclared tools without falling back to any whitelist", () => {
    expect(canConnect("nope", "msfragger-closed", BY_NAME, TYPES, t).ok).toBe(false);
    expect(canConnect("msconvert", "nope", BY_NAME, TYPES, t).ok).toBe(false);
    expect(canConnect("ws-demo", "msfragger-closed", BY_NAME, TYPES, t).ok).toBe(false);
  });
});

describe("canConnect — backend/frontend parity matrix", () => {
  it.each(PARITY_CASES)("%s -> %s === %s", (from, to, expected) => {
    expect(canConnect(from, to, BY_NAME, TYPES, t).ok).toBe(expected);
  });
});

describe("wouldCreateCycle", () => {
  it("detects direct and transitive back-edges and self loops", () => {
    expect(wouldCreateCycle([{ from: "a", to: "b" }], "b", "a")).toBe(true);
    expect(
      wouldCreateCycle(
        [
          { from: "a", to: "b" },
          { from: "b", to: "c" },
        ],
        "c",
        "a",
      ),
    ).toBe(true);
    expect(
      wouldCreateCycle(
        [
          { from: "a", to: "b" },
          { from: "b", to: "c" },
        ],
        "a",
        "c",
      ),
    ).toBe(false);
    expect(wouldCreateCycle([], "a", "a")).toBe(true);
  });
});

describe("describeConnectionRejection", () => {
  const noFlags = { isSelf: false, isDuplicate: false, isCycle: false };

  it("prioritizes self > duplicate > cycle > incompatible", () => {
    expect(
      describeConnectionRejection(
        "msconvert",
        "msconvert",
        { isSelf: true, isDuplicate: true, isCycle: true },
        t,
      ).message,
    ).toContain("它自己");
    expect(
      describeConnectionRejection(
        "msconvert",
        "MSFragger (closed)",
        { ...noFlags, isDuplicate: true },
        t,
      ).message,
    ).toContain("已经存在");
    expect(
      describeConnectionRejection(
        "PeptideProphet",
        "MSFragger (closed)",
        { ...noFlags, isCycle: true },
        t,
      ).message,
    ).toContain("循环依赖");
    expect(
      describeConnectionRejection("msconvert", "PeptideProphet", noFlags, t).message,
    ).toContain("不能作为");
  });
});
