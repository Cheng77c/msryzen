import { describe, expect, it } from "vitest";

import { logPollParams, nextLogPollDelay } from "./log-poll";

describe("nextLogPollDelay", () => {
  it("keeps the base interval after a good answer", () => {
    expect(nextLogPollDelay(200, 1000, 0)).toBe(1000);
  });
  it("stops on 400, 403 and 404", () => {
    expect(nextLogPollDelay(400, 1000, 0)).toBeNull();
    expect(nextLogPollDelay(403, 1000, 0)).toBeNull();
    expect(nextLogPollDelay(404, 1000, 0)).toBeNull();
  });
  it("backs off on 5xx and on a failed request, up to a cap", () => {
    expect(nextLogPollDelay(503, 1000, 1)).toBe(2000);
    expect(nextLogPollDelay(null, 1000, 2)).toBe(4000);
    expect(nextLogPollDelay(500, 1000, 20)).toBe(30000);
  });
});

describe("logPollParams", () => {
  it("carries the session id so a demo backend can resolve the workspace", () => {
    const p = logPollParams("/w/.studio-demo-workspaces/t1/jobs/t1/bu/x", 7, "t1");
    expect(p.get("thread_id")).toBe("t1");
    expect(p.get("offset")).toBe("7");
  });
  it("omits thread_id when no session is open", () => {
    expect(logPollParams("/w/a", 0, null).has("thread_id")).toBe(false);
  });
});
