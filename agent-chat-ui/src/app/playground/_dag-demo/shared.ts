// Shared topology + palette for the DAG-framework comparison demos
// (/playground/{reaflow,cytoscape,g6,rf-elk}-demo).
//
// One source of truth keeps the demos honest: every framework gets the
// exact same graph and the same visual palette, so any visible difference
// in the output is attributable to the framework, not to data drift.

export type Family =
  | "convert"
  | "database"
  | "search"
  | "rescore"
  | "fdr"
  | "report"
  | "quant";

export interface DemoNode {
  id: string;
  family: Family;
  label: string;
  paramsCount: number;
}

export interface DemoEdge {
  id: string;
  from: string;
  to: string;
}

/** fp-lfq-mbr.yaml — 7 nodes, 10 edges, 3 long skip-edges. */
export const DEMO_NODES: DemoNode[] = [
  { id: "convert",   family: "convert",  label: "msconvert",            paramsCount: 1 },
  { id: "database",  family: "database", label: "philosopher database", paramsCount: 2 },
  { id: "search",    family: "search",   label: "MSFragger (closed)",   paramsCount: 16 },
  { id: "rescore",   family: "rescore",  label: "Percolator",           paramsCount: 3 },
  { id: "to_pepxml", family: "rescore",  label: "Percolator → pepXML",  paramsCount: 2 },
  { id: "report",    family: "report",   label: "philosopher report",   paramsCount: 10 },
  { id: "quant",     family: "quant",    label: "IonQuant",             paramsCount: 9 },
];

export const DEMO_EDGES: DemoEdge[] = [
  { id: "e1",  from: "convert",   to: "search" },
  { id: "e2",  from: "convert",   to: "to_pepxml" }, // skip
  { id: "e3",  from: "convert",   to: "quant" },     // long skip
  { id: "e4",  from: "database",  to: "search" },
  { id: "e5",  from: "database",  to: "report" },    // long skip
  { id: "e6",  from: "search",    to: "rescore" },
  { id: "e7",  from: "search",    to: "to_pepxml" }, // skip
  { id: "e8",  from: "rescore",   to: "to_pepxml" },
  { id: "e9",  from: "to_pepxml", to: "report" },
  { id: "e10", from: "report",    to: "quant" },
];

export const FAMILY_COLOR: Record<Family, { border: string; soft: string }> = {
  convert:  { border: "#a09d96", soft: "#efe9de" },
  database: { border: "#e8a55a", soft: "#f7e9d2" },
  search:   { border: "#cc785c", soft: "#f5e0d6" },
  rescore:  { border: "#c79532", soft: "#f3e7c8" },
  fdr:      { border: "#6b8f71", soft: "#dde6dd" },
  report:   { border: "#87867f", soft: "#efe9de" },
  quant:    { border: "#5db8a6", soft: "#d8ebe5" },
};

export const NODE_W = 200;
export const NODE_H = 78;
export const CANVAS_BG = "#eae9e1";
export const NODE_BG = "#faf9f5";
export const NODE_BORDER = "#e8e6dc";
export const TEXT_INK = "#141413";
export const TEXT_MUTED = "#5e5d59";
export const EDGE_STROKE = "#a09d96";

/** What the comparison header should show under every demo. */
export const DEMO_META = {
  topologyDesc:
    "7 nodes · 10 edges · 3 long skip-edges (convert→quant, convert→to_pepxml, database→report)",
  hint:
    "Every edge should route through orthogonal channels with zero overlap. Long skip-edges should travel around intermediate nodes, not through them.",
};
