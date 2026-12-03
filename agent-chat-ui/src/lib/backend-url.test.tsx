// The browser-side call sites must resolve `?apiUrl=` per request, not at
// import time: the modules below are imported before any test sets the query
// parameter, so a module-level constant would freeze the build-time
// NEXT_PUBLIC_API_URL here and the page would talk to a different backend
// than the chat stream.
import { render, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { resolveSdkApiUrl } from "@/lib/backend-url";
import { createClient } from "@/providers/client";
import { registerThread } from "@/components/thread/shell/useRegisteredThreadId";
import { fetchGraphDoc, saveGraphDoc, type GraphDocV3 } from "@/lib/graph-doc";
import { saveV2Snapshot } from "@/lib/tabbed-draft-sync";
import { fetchToolRegistry } from "@/lib/tool-registry/registry";
import { loadArtifactTypes, resetArtifactTypes } from "@/lib/tool-registry/artifact-types";
import { RunsSection } from "@/components/thread/panels/workbench/inspector/RunsSection";

const OTHER = "https://backend.example";

function stubFetch(body: unknown) {
  const fetchMock = vi.fn(
    async (_url: RequestInfo | URL, _init?: RequestInit) =>
      ({ ok: true, status: 200, json: async () => body }) as Response,
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

beforeEach(() => {
  vi.unstubAllGlobals();
  resetArtifactTypes();
  vi.stubEnv("NEXT_PUBLIC_API_URL", "http://build-time.invalid");
  window.history.replaceState({}, "", `/?apiUrl=${encodeURIComponent(OTHER)}`);
});

afterEach(() => {
  vi.unstubAllEnvs();
  window.history.replaceState({}, "", "/");
});

describe("browser API base is resolved at request time", () => {
  it("graph document GET", async () => {
    const fetchMock = stubFetch({ doc: null });
    await fetchGraphDoc("t1");
    expect(String(fetchMock.mock.calls[0][0])).toBe(`${OTHER}/graph-docs?thread_id=t1`);
  });

  it("graph document PUT", async () => {
    // The writes used to be hard-coded to the Next proxy: with `?apiUrl=`
    // pointing elsewhere the canvas read from one backend and wrote to another.
    const fetchMock = stubFetch({ ok: true, updated_at: "t", version: 2 });
    const doc = { schema_version: 3, active_tab_id: null, tabs: [] } as GraphDocV3;
    await saveGraphDoc("t1", doc, 1);
    expect(String(fetchMock.mock.calls[0][0])).toBe(`${OTHER}/graph-docs`);
    const sent = JSON.parse(String(fetchMock.mock.calls[0][1]?.body));
    expect(sent.base_version).toBe(1);
  });

  it("v2 snapshot POST", async () => {
    const fetchMock = stubFetch({ ok: true, updated_at: "t" });
    await saveV2Snapshot("t1", "bottom-up", {
      schema_version: 2, active_tab_id: "tab-1", tabs: [], source: "user",
    });
    expect(String(fetchMock.mock.calls[0][0])).toBe(`${OTHER}/dag-snapshots/v2`);
  });

  it("tool registry GET", async () => {
    const fetchMock = stubFetch({ rev: "r1", tools: [], invalid: [] });
    await fetchToolRegistry("t1");
    expect(String(fetchMock.mock.calls[0][0])).toBe(`${OTHER}/api/tools?thread_id=t1`);
  });

  it("artifact type table GET", async () => {
    const fetchMock = stubFetch({ types: [] });
    await loadArtifactTypes();
    expect(String(fetchMock.mock.calls[0][0])).toBe(`${OTHER}/api/artifact-types`);
  });

  it("step run history GET", async () => {
    const fetchMock = stubFetch({ runs: [] });
    render(
      <RunsSection
        threadId="t1"
        tabId="tab-1"
        panel="bottom-up"
        stepId="B"
        pinnedNodeId={null}
        onPin={vi.fn()}
      />,
    );
    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    expect(String(fetchMock.mock.calls[0][0])).toBe(
      `${OTHER}/dag-tab-runs/steps/B?thread_id=t1&tab_id=tab-1&panel=bottom-up&shards=all&limit=50`,
    );
  });

  it("falls back to absolute ${window.location.origin}/api for SDK callers when NEXT_PUBLIC_API_URL is unset", async () => {
    vi.stubEnv("NEXT_PUBLIC_API_URL", "");
    window.history.replaceState({}, "", "/");
    const expectedBase = `${window.location.origin}/api`;

    expect(resolveSdkApiUrl()).toBe(expectedBase);
    expect(resolveSdkApiUrl("")).toBe(expectedBase);
    expect(resolveSdkApiUrl("http://127.0.0.1:2024/")).toBe("http://127.0.0.1:2024");

    const client = createClient("", undefined, undefined) as unknown as { apiUrl?: string };
    expect(client.apiUrl ?? expectedBase).toBe(expectedBase);

    const fetchMock = stubFetch({ thread_id: "t-single" });
    await registerThread("t-single");
    expect(String(fetchMock.mock.calls[0][0])).toBe(`${expectedBase}/threads`);
  });
});
