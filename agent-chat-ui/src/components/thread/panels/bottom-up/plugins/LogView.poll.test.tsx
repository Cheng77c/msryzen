import React from "react";
import { act, render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LogView } from "./inspectorTabs";

function stubFetch(logStatus: number) {
  const fn = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.startsWith("/api/nodes")) {
      return new Response(
        JSON.stringify({ nodes: [{ output_dir: "/ws/run", status: "RUNNING" }] }),
        { status: 200 },
      );
    }
    return new Response(JSON.stringify({ error: "x" }), { status: logStatus });
  });
  vi.stubGlobal("fetch", fn);
  return () => fn.mock.calls.filter((c) => String(c[0]).startsWith("/api/logs")).length;
}

describe("LogView polling", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  const run = async (status: number) => {
    const logCalls = stubFetch(status);
    render(<LogView nodeId="n-1" tool="msconvert" />);
    await act(async () => { await vi.advanceTimersByTimeAsync(100); });
    const first = logCalls();
    await act(async () => { await vi.advanceTimersByTimeAsync(60000); });
    return { first, total: logCalls() };
  };

  it.each([400, 403, 404])("stops after a %i answer", async (status) => {
    const { first, total } = await run(status);
    expect(first).toBe(1);
    expect(total).toBe(1);
  });

  it("keeps retrying (with backoff) after a 503", async () => {
    const { first, total } = await run(503);
    expect(first).toBe(1);
    expect(total).toBeGreaterThan(3);
    expect(total).toBeLessThan(30); // backed off, not every 2 s
  });
  it.each(["short", "regrown", "terminal-reset"])("clears rewritten content and echoes the token (%s)", async (scenario) => {
    const regrown = scenario === "regrown";
    const requests: URLSearchParams[] = [];
    const fn = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).startsWith("/api/nodes")) {
        return new Response(JSON.stringify({ nodes: [{ output_dir: "/ws/run" }] }));
      }
      const params = new URL(String(input), "http://localhost").searchParams;
      requests.push(params);
      const pages = [
        { lines: ["OLD"], offset: 100, file_token: "old-token" },
        { lines: regrown ? ["NEW", "regrown"] : [], offset: regrown ? 120 : 0,
          file_token: regrown ? "new-token" : undefined, reset: true, done: scenario === "terminal-reset" },
        { lines: regrown ? ["last"] : ["NEW"], offset: 140, file_token: "last-token", done: true },
      ];
      return new Response(JSON.stringify(pages[requests.length - 1]));
    });
    vi.stubGlobal("fetch", fn);
    const { container } = render(<LogView nodeId="n-1" tool="msconvert" />);
    await act(async () => { await vi.advanceTimersByTimeAsync(100); });
    expect(container.textContent).toContain("OLD");
    await act(async () => { await vi.advanceTimersByTimeAsync(2000); });
    expect(container.textContent).not.toContain("OLD");
    expect(requests[1].get("file_token")).toBe("old-token");
    expect(requests[1].get("offset")).toBe("100");
    await act(async () => { await vi.advanceTimersByTimeAsync(2000); });
    expect(requests[2].get("offset")).toBe(regrown ? "120" : "0");
    expect(requests[2].get("file_token")).toBe(regrown ? "new-token" : null);
    expect(container.textContent).toContain("NEW");
    if (regrown) {
      expect(container.textContent).toContain("regrown");
      expect(container.textContent).toContain("last");
    }
  });

});
