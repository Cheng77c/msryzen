import { createElement } from "react";
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { OutputPreview } from "../../bottom-up/plugins/inspectorTabs";
import {
  DEFAULT_VIEWER,
  TableWithFactsViewer,
  ViewerTdViewer,
  pickViewer,
  registerViewer,
  registerViewerId,
  viewerById,
  viewerFor,
} from "./registry";

const Demo = () => null;
const DemoSpecial = () => null;

describe("viewer registry", () => {
  it("an exact type wins", () => {
    expect(viewerFor("psm_tsv")).toBe(TableWithFactsViewer);
    expect(viewerFor("protein_tsv")).toBe(TableWithFactsViewer);
    registerViewer("demo", Demo);
    registerViewer("demo.special", DemoSpecial);
    expect(viewerFor("demo")).toBe(Demo);
    expect(viewerFor("demo.special")).toBe(DemoSpecial);
  });

  it("a refined type falls back to its parent", () => {
    expect(viewerFor("psm_tsv.percolator")).toBe(TableWithFactsViewer);
    registerViewer("demo_parent", Demo);
    expect(viewerFor("demo_parent.child")).toBe(Demo);
  });

  it("anything else gets the default table preview, one level up only (as the backend)", () => {
    expect(DEFAULT_VIEWER).toBe(OutputPreview);
    expect(viewerFor("mzml")).toBe(OutputPreview);
    expect(viewerFor(null)).toBe(OutputPreview);
    expect(viewerFor("psm_tsv.a.b")).toBe(OutputPreview);
  });

  it("the psm/protein viewer is the table preview under the result facts", () => {
    // Without a node there are no facts to fetch, so only the preview shows.
    render(createElement(TableWithFactsViewer, { nodeId: null, outputFiles: [] }));
    expect(screen.queryByTestId("facts-section")).toBeNull();
    expect(screen.getByText("运行完成后可预览产物。")).toBeInTheDocument();
  });
});

describe("viewer id registry", () => {
  it("takes the first declared viewer that is available and registered", () => {
    expect(pickViewer([
      { id: "viewer-td", available: true },
      { id: "table", available: true },
    ])?.component).toBe(ViewerTdViewer);
    expect(pickViewer([
      { id: "viewer-td", available: false, reason: "no candidates" },
      { id: "facts_table", available: true },
      { id: "table", available: true },
    ])).toMatchObject({ id: "facts_table", component: TableWithFactsViewer });
  });

  it("skips an id the frontend does not know, and says null when nothing fits", () => {
    expect(pickViewer([
      { id: "from-the-future", available: true },
      { id: "table", available: true },
    ])?.id).toBe("table");
    expect(pickViewer([{ id: "from-the-future", available: true }])).toBeNull();
    expect(pickViewer([{ id: "table", available: false }])).toBeNull();
    expect(pickViewer(undefined)).toBeNull();
  });

  it("a registered id is found by pickViewer", () => {
    registerViewerId("demo-viewer", Demo);
    expect(viewerById("demo-viewer")).toBe(Demo);
    expect(pickViewer([{ id: "demo-viewer", available: true }])?.component).toBe(Demo);
  });
});
