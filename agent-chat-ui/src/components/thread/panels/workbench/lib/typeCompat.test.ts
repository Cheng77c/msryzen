import { describe, expect, it } from "vitest";

import type { ArtifactTypeTable } from "@/lib/tool-registry/artifact-types";
import type { RegistryTool } from "@/lib/tool-registry/registry";
import {
  BU_CONNECTION_RULES,
  isConnectionAllowed,
} from "../../bottom-up/plugins/connectionRules";
import { translate, type Translator } from "@/i18n";
import { canConnect } from "./typeCompat";

// 词典的键集合由 i18n 自己的测试盯着；这里只要一个中文翻译函数。
const t: Translator = (key, params) => translate("zh", key, params);

/** The real manifest declarations (`/api/tools` → declared_inputs /
 *  declared_outputs), trimmed to the type ids: what each tool says it
 *  produces, and each input slot as [role, type]. Generated from
 *  service/specs.py's TOOL_SPECS. */
type Decl = { out: string[]; in: [string, string][] };

const DECLARED: Record<string, Decl> = {
  "abacus":                { out: ["combined_tsv", "tsv"], in: [["peptides", "pepxml.interact"], ["proteins", "protxml"], ["psms", "psm_tsv"]] },
  "crystalc":              { out: ["pepxml"], in: [["database", "fasta"], ["psms", "pepxml"], ["spectra", "mzml"]] },
  "diann":                 { out: ["diann_report", "file", "tsv"], in: [["library", "speclib_tsv"], ["spectra", "mzml"], ["spectra_bruker_d", "bruker_d"], ["spectra_mzxml", "mzxml"], ["spectra_raw", "raw"]] },
  "diatracer":             { out: ["mzml"], in: [["spectra", "bruker_d"]] },
  "diaumpire":             { out: ["mzml"], in: [["spectra", "mzml"], ["spectra_mzxml", "mzxml"]] },
  "easypqp":               { out: ["speclib_tsv"], in: [["pepxml", "pepxml"], ["pepxml_xml", "file"], ["psms", "psm_tsv"], ["spectra", "mzml"], ["spectra_mzxml", "mzxml"]] },
  "freequant":             { out: ["ion_tsv", "peptide_tsv", "psm_tsv.quant"], in: [["psms", "psm_tsv"], ["spectra", "mzml"], ["spectra_bruker_d", "bruker_d"], ["spectra_mzxml", "mzxml"], ["spectra_raw", "raw"]] },
  "ionquant":              { out: ["combined_tsv", "file", "ion_tsv", "peptide_tsv", "protein_tsv", "psm_tsv.quant"], in: [["annotation", "annotation_tsv"], ["glyco_masses", "file"], ["psms", "psm_tsv"], ["spectra", "mzml"], ["spectra_mzxml", "mzxml"]] },
  "iprophet":              { out: ["pepxml.interact"], in: [["psms", "pepxml.interact"]] },
  "labelquant":            { out: ["ion_tsv", "peptide_tsv", "psm_tsv.quant"], in: [["psms", "psm_tsv"], ["spectra", "mzml"], ["spectra_bruker_d", "bruker_d"], ["spectra_mzxml", "mzxml"], ["spectra_raw", "raw"]] },
  "maxquant":              { out: ["maxquant_txt"], in: [["database", "fasta"], ["spectra", "raw"], ["spectra_bruker_d", "bruker_d"], ["spectra_mzml", "mzml"]] },
  "msbooster":             { out: ["pin"], in: [["fragger_params", "fragger_params"], ["pin", "pin"], ["spectra", "mzml"], ["spectra_mzxml", "mzxml"]] },
  "msconvert":             { out: ["file", "mgf", "mzml", "mzxml"], in: [["spectra", "raw"], ["spectra_bruker_d", "bruker_d"], ["spectra_mzml", "mzml"], ["spectra_mzxml", "mzxml"], ["spectra_wiff", "wiff"]] },
  "msfragger-closed":      { out: ["fragger_params", "pepxml", "pin"], in: [["database", "fasta"], ["spectra", "mzml"], ["spectra_mzxml", "mzxml"]] },
  "opair":                 { out: ["psm_tsv"], in: [["psms", "psm_tsv"], ["spectra", "mzml"], ["spectra_mzxml", "mzxml"]] },
  "peptideprophet":        { out: ["pepxml.interact"], in: [["database", "fasta"], ["psms", "pepxml"]] },
  "percolator":            { out: ["percolator_tsv"], in: [["pin", "pin"], ["pin_tsv", "tsv"]] },
  "percolator-to-pepxml":  { out: ["pepxml.interact"], in: [["pepxml", "pepxml"], ["percolator_psms", "percolator_tsv"], ["pin", "pin"], ["spectra", "mzml"]] },
  "philosopher-database":  { out: ["fasta.target_decoy"], in: [["database", "fasta"]] },
  "philosopher-report":    { out: ["file", "ion_tsv", "peptide_tsv", "protein_tsv", "psm_tsv"], in: [["database", "fasta"], ["psms", "pepxml.interact"]] },
  "proteinprophet":        { out: ["protxml"], in: [["psms", "pepxml.interact"]] },
  "ptmprophet":            { out: ["pepxml.mod"], in: [["psms", "pepxml.interact"], ["spectra", "mzml"], ["spectra_mzxml", "mzxml"]] },
  "ptmshepherd":           { out: ["file", "ptmshepherd_tsv"], in: [["psms", "psm_tsv"], ["spectra", "mzml"]] },
  "tmtintegrator":         { out: ["tmt_abundance_tsv", "tsv"], in: [["annotation", "annotation_tsv"], ["psms", "psm_tsv.quant"]] },
  "topfd":                 { out: ["feature.ms1", "feature.ms2", "file", "msalign.ms1", "msalign.ms2"], in: [["spectra", "mzml"], ["spectra_mzxml", "mzxml"]] },
  "toppic":                { out: ["file", "proteoform_tsv", "prsm_tsv"], in: [["database", "fasta"], ["feature", "feature.ms2"], ["spectra", "msalign.ms2"]] },
};

function tool(name: string, decl?: Decl): RegistryTool {
  return {
    name, label: `L:${name}`, summary: "", family: [], version: "1",
    origin: "builtin", available: true, unavailable_reason: null,
    multi_parent: "single", inputs: [], outputs: [],
    ...(decl
      ? {
          declared_outputs: decl.out.map((type) => ({ pattern: `*.${type}`, type })),
          declared_inputs: decl.in.map(([role, type]) => ({ role, type })),
        }
      : {}),
  };
}

const BY_NAME: Record<string, RegistryTool> = {
  ...Object.fromEntries(
    Object.entries(DECLARED).map(([name, decl]) => [name, tool(name, decl)]),
  ),
  // A workspace pack whose manifest declared no inputs/outputs.
  "ws-demo": tool("ws-demo"),
};

const TYPES: ArtifactTypeTable = Object.fromEntries(
  [
    ...new Set(
      Object.values(DECLARED).flatMap((d) => [...d.out, ...d.in.map(([, t]) => t)]),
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

describe("canConnect — a declared output filling a declared slot", () => {
  it("msconvert → topfd on mzml", () => {
    expect(canConnect("msconvert", "topfd", BY_NAME, TYPES, t)).toEqual({
      ok: true,
      via: { output_type: "mzml", slot: "spectra" },
    });
  });

  it("topfd → toppic, which it can feed two ways", () => {
    const verdict = canConnect("topfd", "toppic", BY_NAME, TYPES, t);
    expect(verdict.ok).toBe(true);
    // topfd satisfies two of toppic's slots — msalign.ms2 → spectra and
    // feature.ms2 → feature. `via` names whichever declaration matched first,
    // which depends on the order the manifest lists them in, so accept either
    // rather than pinning this fixture's (alphabetical) order.
    expect([
      { output_type: "msalign.ms2", slot: "spectra" },
      { output_type: "feature.ms2", slot: "feature" },
    ]).toContainEqual(verdict.via);
  });

  it("philosopher-database → msfragger-closed: fasta.target_decoy refines fasta", () => {
    expect(canConnect("philosopher-database", "msfragger-closed", BY_NAME, TYPES, t)).toEqual({
      ok: true,
      via: { output_type: "fasta.target_decoy", slot: "database" },
    });
  });

  it("freequant → tmtintegrator on psm_tsv.quant", () => {
    // tmtintegrator's psms slot asks for psm_tsv.quant itself, so this is an
    // exact match rather than the refinement the plan guessed at.
    expect(canConnect("freequant", "tmtintegrator", BY_NAME, TYPES, t)).toEqual({
      ok: true,
      via: { output_type: "psm_tsv.quant", slot: "psms" },
    });
  });
});

describe("canConnect — refusals", () => {
  it("toppic → topfd is refused, naming both sides' types", () => {
    const verdict = canConnect("toppic", "topfd", BY_NAME, TYPES, t);
    expect(verdict.ok).toBe(false);
    // What the upstream can give…
    expect(verdict.reason).toContain("prsm_tsv");
    expect(verdict.reason).toContain("proteoform_tsv");
    // …and what the downstream needs.
    expect(verdict.reason).toContain("mzml");
    expect(verdict.reason).toContain("mzxml");
  });

  it("refinement only goes one way: a plain psm_tsv cannot fill a psm_tsv.quant slot", () => {
    // opair produces psm_tsv; tmtintegrator wants psm_tsv.quant.
    expect(canConnect("opair", "tmtintegrator", BY_NAME, TYPES, t).ok).toBe(false);
  });
});

describe("canConnect — falling back to the rule table", () => {
  // The rule table allows this pair; the declarations do not (see the
  // divergence list below), which makes it a clean probe for the fallback.
  const RULE_ALLOWS = ["msfragger-closed", "philosopher-report"] as const;

  it("uses the declarations when both ends have them", () => {
    expect(canConnect(...RULE_ALLOWS, BY_NAME, TYPES, t).ok).toBe(false);
  });

  it("falls back when one end declares nothing", () => {
    const undeclared = { ...BY_NAME, "philosopher-report": tool("philosopher-report") };
    expect(canConnect(...RULE_ALLOWS, undeclared, TYPES, t).ok).toBe(true);
  });

  it("falls back while the artifact type table has not loaded", () => {
    expect(canConnect(...RULE_ALLOWS, BY_NAME, {}, t).ok).toBe(true);
  });

  it("an undeclared workspace tool keeps exactly the rule table's answer", () => {
    expect(canConnect("ws-demo", "msfragger-closed", BY_NAME, TYPES, t).ok).toBe(
      isConnectionAllowed("ws-demo", "msfragger-closed"),
    );
  });
});

describe("derived type matrix vs dag-connections.json", () => {
  // Characterisation only — C2a does not change either side. Every edge the
  // hand-written rule table allows SHOULD also pass the type check; the three
  // that do not are real gaps in the declarations, left for B1a's difference
  // table to settle:
  //   · msfragger-closed → philosopher-report, ptmprophet → philosopher-report
  //     philosopher-report's psms slot asks for pepxml.interact, which is what
  //     PeptideProphet/iProphet emit — a raw pepXML or a PTMProphet pepxml.mod
  //     does not satisfy it, so the rule table is the looser of the two.
  //   · philosopher-report → tmtintegrator
  //     philosopher-report emits a plain psm_tsv while tmtintegrator's slot
  //     asks for psm_tsv.quant; refinement does not work in that direction.
  it("reproduces every rule-table edge except three known gaps", () => {
    const notReproduced: string[] = [];
    for (const [from, tos] of Object.entries(BU_CONNECTION_RULES)) {
      for (const to of tos) {
        if (!DECLARED[from] || !DECLARED[to]) continue;
        if (!canConnect(from, to, BY_NAME, TYPES, t).ok) {
          notReproduced.push(`${from} → ${to}`);
        }
      }
    }
    expect(notReproduced.sort()).toEqual([
      "msfragger-closed → philosopher-report",
      "philosopher-report → tmtintegrator",
      "ptmprophet → philosopher-report",
    ]);
  });

  it("covers the whole rule table — every tool in it declares its slots", () => {
    const undeclared = new Set<string>();
    for (const [from, tos] of Object.entries(BU_CONNECTION_RULES)) {
      for (const name of [from, ...tos]) {
        if (!DECLARED[name]) undeclared.add(name);
      }
    }
    expect([...undeclared]).toEqual([]);
  });
});
