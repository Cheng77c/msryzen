import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { OutputsSection } from "./OutputsSection";

// G4FIX-1: while /node-artifacts is unavailable the fallback list decides the
// "open in visualization" entry. DIA-NN 1.8 output cannot be imported by the viewer.
beforeEach(() => {
  vi.unstubAllGlobals();
  vi.stubGlobal("fetch", vi.fn(async () => ({ ok: false, status: 500, json: async () => ({}) }) as Response));
});
afterEach(() => cleanup());

function show(toolName: string, file: string) {
  render(
    <OutputsSection nodeId="n1" outputFiles={[file]} tool={undefined} toolName={toolName} />,
  );
}

describe("OutputsSection fallback when /node-artifacts fails", () => {
  it("offers no viewer entry for a DIA-NN product", async () => {
    show("diann", "/o/report.tsv");
    await screen.findByTestId("outputs-section");
    await new Promise((r) => setTimeout(r, 50));
    expect(screen.queryByTestId("open-in-viewer")).toBeNull();
  });

  it("still offers it for a TopPIC product (the check can fail)", async () => {
    show("toppic", "/o/x_toppic_prsm.tsv");
    expect(await screen.findByTestId("open-in-viewer")).toBeInTheDocument();
  });
});

describe("OutputsSection recipe & format adaptation entries", () => {
  it("shows OpenInViewer when a saved recipe is available", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            node_id: "n1",
            origin_node_id: "n1",
            via: "own",
            recipe_available: true,
            recipe_name: "DIA-NN TSV",
            adapt_available: false,
            artifacts: [
              {
                path: "/o/report.tsv",
                type: "diann_report",
                viewers: [{ id: "table", available: true }],
              },
            ],
          }),
          { status: 200 },
        ),
      ),
    );
    show("diann", "/o/report.tsv");
    expect(await screen.findByTestId("open-in-viewer")).toBeInTheDocument();
    expect(screen.queryByTestId("adapt-in-viewer")).toBeNull();
  });

  it("shows AdaptInViewer when !canOpen and adapt_available is true", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            node_id: "n1",
            origin_node_id: "n1",
            via: "own",
            recipe_available: false,
            recipe_name: null,
            adapt_available: true,
            artifacts: [
              {
                path: "/o/psm.tsv",
                type: "psm_tsv",
                viewers: [
                  { id: "viewer-td", available: false, reason: "no built-in view" },
                  { id: "table", available: true },
                ],
              },
            ],
          }),
          { status: 200 },
        ),
      ),
    );
    show("msfragger-closed", "/o/psm.tsv");
    expect(await screen.findByTestId("adapt-in-viewer")).toBeInTheDocument();
    expect(screen.queryByTestId("open-in-viewer")).toBeNull();
  });
});
