// Design C2: GraphCanvas.tsx is the only source file allowed to import X6
// (`@antv/x6` or any `@antv/x6-*` package), so swapping the canvas library
// later touches one file.
import { readdirSync, readFileSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { describe, expect, it } from "vitest";

const SRC = resolve(__dirname, "../../../..");

// src/app/playground/ holds throwaway canvas-library spikes (rf-bu-spike is
// the X6-vs-React-Flow comparison that picked X6); it is not product code.
const EXCLUDED_DIRS = ["app/playground/"];

const X6_IMPORT =
  /(?:\bfrom\s*|\bimport\s*\(\s*|\brequire\s*\(\s*|^\s*import\s+)["']@antv\/x6(?:[-/][^"']*)?["']/m;

function sourceFiles(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
    const p = join(dir, e.name);
    if (e.isDirectory()) return sourceFiles(p);
    return /\.tsx?$/.test(e.name) && !/\.test\./.test(e.name) ? [p] : [];
  });
}

describe("X6 boundary", () => {
  it("only panels/workbench/GraphCanvas.tsx imports @antv/x6", () => {
    const importers = sourceFiles(SRC)
      .map((p) => relative(SRC, p).split("\\").join("/"))
      .filter((rel) => !EXCLUDED_DIRS.some((d) => rel.startsWith(d)))
      .filter((rel) => X6_IMPORT.test(readFileSync(join(SRC, rel), "utf8")));
    expect(importers).toEqual(["components/thread/panels/workbench/GraphCanvas.tsx"]);
  });

  it("the pattern catches static, type-only, sub-package and dynamic imports but not comments", () => {
    expect(X6_IMPORT.test('import { Graph } from "@antv/x6";')).toBe(true);
    expect(X6_IMPORT.test("import type { Node } from '@antv/x6';")).toBe(true);
    expect(X6_IMPORT.test('import { register } from "@antv/x6-react-shape";')).toBe(true);
    expect(X6_IMPORT.test('const m = await import("@antv/x6");')).toBe(true);
    expect(X6_IMPORT.test('import "@antv/x6/dist/index.css";')).toBe(true);
    expect(X6_IMPORT.test("// statically pulls in @antv/x6 (~15MB of JS)")).toBe(false);
  });
});

// D1b: choosing nodes for comparison is done with a modified click that the
// existing node:click event already carries. A selection or rubber-band plugin
// would take over the left-button drag that the canvas gives to panning, node
// moves and edge drawing, so GraphCanvas.tsx must not bring one in.
describe("X6 multi-select boundary", () => {
  const CANVAS = join(SRC, "components/thread/panels/workbench/GraphCanvas.tsx");
  const canvasSource = () => readFileSync(CANVAS, "utf8");
  const SELECTION_PLUGIN = /@antv\/x6-plugin-selection|\brubberband\b|\bpluginSelection\b|\.use\(\s*new\s+Selection\b/;

  it("GraphCanvas.tsx brings in no selection or rubber-band plugin", () => {
    expect(SELECTION_PLUGIN.test(canvasSource())).toBe(false);
  });

  it("the guard pattern catches an import, a rubber-band option and a use() call", () => {
    expect(SELECTION_PLUGIN.test('import { Selection } from "@antv/x6-plugin-selection";')).toBe(true);
    expect(SELECTION_PLUGIN.test("const g = new Graph({ selecting: { rubberband: true } });")).toBe(true);
    expect(SELECTION_PLUGIN.test("g.use(new Selection({}));")).toBe(true);
    expect(SELECTION_PLUGIN.test("// a plain click selects the one node")).toBe(false);
  });

  it("a modified node click goes through isMultiSelectClick, and panning stays on the left button and the wheel", () => {
    const src = canvasSource();
    expect(/g\.on\("node:click"[\s\S]{0,400}isMultiSelectClick\(e\)[\s\S]{0,200}onNodeToggle/.test(src)).toBe(true);
    expect(src).toContain('eventTypes: ["leftMouseDown", "mouseWheel"]');
  });
});
