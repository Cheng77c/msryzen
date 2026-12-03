// Request contract of presets-api against /api/presets and /api/templates.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { deleteTemplate, setPresetEnabled } from "./presets-api";

let urls: string[] = [];
let status = 200;
beforeEach(() => {
  urls = [];
  status = 200;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    urls.push(String(input));
    return { ok: status < 300, status, json: async () => ({}) } as Response;
  }));
});
afterEach(() => vi.unstubAllGlobals());

describe("presets-api contract", () => {
  it("refuses to delete a template without a valid scope instead of sending scope=undefined", async () => {
    await expect(deleteTemplate("t1", undefined, "th")).rejects.toMatchObject({ code: "SCOPE_REQUIRED" });
    expect(urls).toEqual([]);
  });

  it("deletes a template with its scope and thread_id", async () => {
    await deleteTemplate("t1", "global", "th");
    expect(urls).toEqual(["/api/templates/t1?scope=global&thread_id=th"]);
  });

  it("maps a 403 without detail to a read-only demo error", async () => {
    status = 403;
    await expect(setPresetEnabled("global", "p", true, null)).rejects.toMatchObject({
      status: 403, code: "DEMO_READ_ONLY", message: expect.stringMatching(/demo/i),
    });
  });
});
