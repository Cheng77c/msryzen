import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { OutputsSection } from "./OutputsSection";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it("requires an explicit recipe selection and sends the selected id", async () => {
  const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
    if (url.includes("node-artifacts")) return new Response(JSON.stringify({
      node_id: "n1", origin_node_id: "n1", via: "own", recipe_available: false,
      recipe_candidates: [{ recipe_id: "closed", name: "Closed", version: 1 },
                          { recipe_id: "open", name: "Open", version: 5 }],
      adapt_available: false, artifacts: [{ path: "/o/result.tsv", type: null, viewers: [] }],
    }), { status: 200 });
    return new Response(JSON.stringify({ url: "https://viewer.example/result" }), { status: 200 });
  });
  vi.stubGlobal("fetch", fetchMock);
  vi.stubGlobal("open", vi.fn());
  render(<OutputsSection nodeId="n1" outputFiles={["/o/result.tsv"]} tool={undefined} toolName="msfragger-closed" />);
  const select = await screen.findByTestId("recipe-select");
  expect(screen.queryByTestId("open-in-viewer")).toBeNull();
  fireEvent.change(select, { target: { value: "closed" } });
  fireEvent.click(screen.getByTestId("open-in-viewer"));
  await waitFor(() => {
    const call = fetchMock.mock.calls.find(([url]) => url === "/api/visualize");
    expect(call).toBeDefined();
    expect(JSON.parse(String(call?.[1]?.body))).toEqual({ node_id: "n1", recipe_id: "closed" });
  });
});
