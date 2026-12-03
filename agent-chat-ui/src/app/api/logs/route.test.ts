// @vitest-environment node
import { mkdtemp, mkdir, writeFile } from "fs/promises";
import { tmpdir } from "os";
import { join } from "path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { NextRequest } from "next/server";

import { GET } from "./route";

const req = (qs: Record<string, string>) =>
  new NextRequest(`http://localhost/api/logs?${new URLSearchParams(qs)}`);

describe("/api/logs proxy", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("passes the backend refusal through and never reads the local disk", async () => {
    // A directory outside the workspace that holds a readable log.
    const outside = await mkdtemp(join(tmpdir(), "logs-escape-"));
    await mkdir(join(outside, "attempt-01"));
    await writeFile(join(outside, "attempt-01", "x_stdout.log"), "TOP SECRET\n");
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(JSON.stringify({ error: "output_dir is outside the workspace" }), {
          status: 403,
          headers: { "content-type": "application/json" },
        }),
      ),
    );
    const res = await GET(req({ output_dir: outside, tool: "x" }));
    expect(res.status).toBe(403);
    expect(JSON.stringify(await res.json())).not.toContain("TOP SECRET");
  });

  it("answers 503 when the backend is unreachable, without reading local files", async () => {
    const outside = await mkdtemp(join(tmpdir(), "logs-escape-"));
    await writeFile(join(outside, "x_stdout.log"), "TOP SECRET\n");
    vi.stubGlobal("fetch", vi.fn(async () => { throw new Error("ECONNREFUSED"); }));
    const res = await GET(req({ output_dir: outside }));
    expect(res.status).toBe(503);
    expect(JSON.stringify(await res.json())).not.toContain("TOP SECRET");
  });

  it("passes a normal backend answer through", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ lines: ["a"], offset: 2, done: false }), {
        status: 200, headers: { "content-type": "application/json" },
      })),
    );
    const res = await GET(req({ output_dir: "/ws/run" }));
    expect(res.status).toBe(200);
    expect((await res.json()).lines).toEqual(["a"]);
  });
});
