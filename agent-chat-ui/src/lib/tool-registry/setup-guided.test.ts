import { afterEach, describe, expect, it, vi } from "vitest";

import type { ToolTaskSnapshot } from "./setup";
import { guidedStepsOf, isGuidedAwaiting, resumeGuidedTask, startGuidedBatch } from "./setup-guided";

afterEach(() => {
  vi.unstubAllGlobals();
});

const jsonResp = (status: number, body: unknown): Response =>
  ({ ok: status >= 200 && status < 300, status, json: async () => body }) as Response;

const STEP = {
  suite_id: "msfragger",
  version: "4.4",
  source: "manual",
  download_url: "https://vendor.example.org/msfragger",
  license_url: "https://vendor.example.org/msfragger/license",
  instructions: "Download after accepting the license.",
  expected_file: "msfragger-4.4.zip",
  expected_sha256: null,
};

const awaitingTask = (over: Partial<ToolTaskSnapshot> = {}): ToolTaskSnapshot => ({
  task_id: "t-1",
  kind: "pack_acquire",
  targets: ["msfragger@4.4"],
  status: "awaiting_user",
  stage: "awaiting_user",
  downloaded_bytes: 0,
  total_bytes: null,
  message: "setup.task.awaitingUser",
  error_code: null,
  next_step: null,
  official_url: null,
  license_url: null,
  result: null,
  created_at: "",
  updated_at: "",
  finished_at: null,
  awaiting_reason: "manual_download_and_license",
  awaiting_payload: { suites: [STEP] },
  ...over,
});

describe("guided acquisition API client", () => {
  it("opens a guided batch and resumes a waiting task with the exact HTTP contracts", async () => {
    const calls: Array<{ method: string; url: string; body: unknown }> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const method = (init?.method ?? "GET").toUpperCase();
        calls.push({ method, url, body: init?.body ? JSON.parse(String(init.body)) : undefined });
        if (url.endsWith("/api/tools/guided/batch")) return jsonResp(202, { ...awaitingTask(), state: "awaiting_user" });
        return jsonResp(202, awaitingTask({ status: "running", stage: "verifying" }));
      }),
    );

    const started = await startGuidedBatch(["msfragger", "ionquant"]);
    expect(started.task_id).toBe("t-1");
    const resumed = await resumeGuidedTask("t/1", {
      paths_by_suite: { msfragger: "/opt/MSFragger-4.4.jar" },
      accepted_license: true,
    });
    expect(resumed.status).toBe("running");

    expect(calls).toEqual([
      { method: "POST", url: expect.stringMatching(/\/api\/tools\/guided\/batch$/), body: { suites: ["msfragger", "ionquant"] } },
      {
        method: "POST",
        url: expect.stringMatching(/\/api\/tools\/tasks\/t%2F1\/resume$/),
        body: { paths_by_suite: { msfragger: "/opt/MSFragger-4.4.jar" }, accepted_license: true },
      },
    ]);
  });

  it("reads guided steps only from a task that waits for the user's download", () => {
    expect(isGuidedAwaiting(awaitingTask())).toBe(true);
    expect(guidedStepsOf(awaitingTask())).toEqual([STEP]);
    expect(isGuidedAwaiting(awaitingTask({ awaiting_reason: "other" }))).toBe(false);
    expect(isGuidedAwaiting(awaitingTask({ status: "running" }))).toBe(false);
    expect(guidedStepsOf(awaitingTask({ awaiting_payload: { suites: [{ version: "1" }] } }))).toEqual([]);
    expect(guidedStepsOf(awaitingTask({ awaiting_payload: null }))).toEqual([]);
  });
});
