import { act, cleanup, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { loadRegistry, resetToolRegistry, type RegistryTool } from "@/lib/tool-registry/registry";
import { jointStatus } from "./fixtures.test";
import { useRunData } from "./use-run-data";

const LATE_TOOLS: RegistryTool[] = [
  {
    name: "z_deconv",
    label: "ZDeconv",
    summary: "",
    family: ["top-down", "deconvolution"],
    version: "1.0",
    origin: "builtin",
    available: true,
    unavailable_reason: null,
    multi_parent: "single",
    inputs: [],
    outputs: [],
    declared_inputs: [{ role: "spectra", type: "mzml" }],
    declared_outputs: [
      { pattern: "*.msalign", type: "msalign.ms2" },
      { pattern: "*.feature", type: "feature.ms2" },
    ],
  },
  {
    name: "a_search",
    label: "ASearch",
    summary: "",
    family: ["top-down", "search-engine"],
    version: "1.0",
    origin: "builtin",
    available: true,
    unavailable_reason: null,
    multi_parent: "single",
    inputs: [],
    outputs: [],
    declared_inputs: [{ role: "spectra", type: "msalign.ms2" }],
    declared_outputs: [{ pattern: "*_proteoform.tsv", type: "proteoform_tsv" }],
  },
];

afterEach(() => {
  cleanup();
  resetToolRegistry();
  vi.unstubAllGlobals();
});

describe("useRunData reactivity to tool registry load", () => {
  it("recomputes tool order and deconv cache state when /api/tools arrives after initial render", async () => {
    const status = jointStatus({ run_id: "as-late", state: "COMPLETED", mode: "joint" });
    const trials = {
      selection_split: "A",
      effects: [],
      evidence: {},
      trials: [
        {
          trial_id: "t-base",
          cycle_id: 0,
          config: { a_search: { x: 1 }, z_deconv: { y: 1 } },
          split: "A",
          status: "ok",
          pfm: 10,
          role: "baseline",
          cached: { a_search: false },
        },
        {
          trial_id: "t-1",
          cycle_id: 1,
          config: { a_search: { x: 2 }, z_deconv: { y: 2 } },
          split: "A",
          status: "ok",
          pfm: 15,
          role: "explore",
          parent_id: "t-base",
          cached: { a_search: false },
        },
      ],
    };

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/tools")) {
          return Response.json({ rev: "r-late", tools: LATE_TOOLS, invalid: [] });
        }
        if (url.endsWith("/cycles")) return Response.json({ cycles: [] });
        if (url.endsWith("/trials")) return Response.json(trials);
        if (url.endsWith("/hypotheses")) return Response.json({ hypotheses: [] });
        if (url.endsWith("/scratch")) return Response.json({ entries: [] });
        if (url.endsWith("/steering")) return Response.json({ directives: [] });
        if (url.endsWith("/results") || url.endsWith("/candidate-modifications")) return Response.json(null);
        if (url === "/api/autosearch/as-late") return Response.json(status);
        throw new Error(`Unexpected fetch: ${url}`);
      }),
    );

    const { result } = renderHook(() => useRunData("as-late"));

    await waitFor(() => expect(result.current.view?.trials).toHaveLength(2));
    // Before /api/tools loads: alphabetical order puts a_search before z_deconv,
    // and unloaded single-key fallback treats { a_search: false } as ranTopfd=true.
    const before = result.current.view!.trials.find((t) => t.trialId === "t-1")!;
    expect(before.changes.map((c) => c.tool)).toEqual(["a_search", "z_deconv"]);
    expect(before.ranTopfd).toBe(true);

    // Registry arrives late: useRunData must recompute view with pipeline order
    // (z_deconv before a_search) and clear the false-positive ranTopfd flag.
    await act(async () => {
      await loadRegistry(null, true);
    });

    await waitFor(() => {
      const after = result.current.view!.trials.find((t) => t.trialId === "t-1")!;
      expect(after.changes.map((c) => c.tool)).toEqual(["z_deconv", "a_search"]);
      expect(after.ranTopfd).toBe(false);
    });
  });
});
