import { afterEach, describe, expect, it, vi } from "vitest";

import { newIdempotencyKey, refusalKind, submitDag, SUBMIT_RETRY_DELAYS_MS, type SubmitDagBody } from "./dag-run";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

const body = (key?: string): SubmitDagBody => ({
  thread_id: "t", steps: [], raw_paths: [], ...(key ? { idempotency_key: key } : {}),
});
const okReply = () => ({ ok: true, status: 200, json: async () => ({ ok: true, pre_ref: { job_group_id: "jg", node_id: "n", template_id: "x" } }) }) as Response;
const status = (s: number) => ({ ok: false, status: s, json: async () => ({ ok: false, error: "proxy" }) }) as Response;

describe("newIdempotencyKey", () => {
  it("is different every time", () => {
    expect(newIdempotencyKey()).not.toBe(newIdempotencyKey());
  });
});

describe("submitDag resend", () => {
  it("resends with the same key after a network error", async () => {
    vi.useFakeTimers();
    const f = vi.fn()
      .mockRejectedValueOnce(new TypeError("down"))
      .mockResolvedValueOnce(okReply());
    vi.stubGlobal("fetch", f);
    const p = submitDag(body("k1"));
    await vi.advanceTimersByTimeAsync(SUBMIT_RETRY_DELAYS_MS[0]);
    expect((await p).ok).toBe(true);
    const keys = f.mock.calls.map(([, i]) => JSON.parse(String((i as RequestInit).body)).idempotency_key);
    expect(keys).toEqual(["k1", "k1"]);
  });
  it("resends after a 503 and gives up after the last delay", async () => {
    vi.useFakeTimers();
    const f = vi.fn(async () => status(503));
    vi.stubGlobal("fetch", f);
    const p = submitDag(body("k2"));
    await vi.advanceTimersByTimeAsync(SUBMIT_RETRY_DELAYS_MS[0] + SUBMIT_RETRY_DELAYS_MS[1]);
    const res = await p;
    expect(res.ok).toBe(false);
    expect(f).toHaveBeenCalledTimes(1 + SUBMIT_RETRY_DELAYS_MS.length);
  });
  it("treats a response body that cannot be read like a lost connection: resent, then thrown", async () => {
    vi.useFakeTimers();
    const f = vi.fn(async () => ({ ok: true, status: 200, json: async () => { throw new SyntaxError("bad body"); } }) as unknown as Response);
    vi.stubGlobal("fetch", f);
    const p = submitDag(body("k4"));
    const caught = p.catch((e) => e);
    await vi.advanceTimersByTimeAsync(SUBMIT_RETRY_DELAYS_MS[0] + SUBMIT_RETRY_DELAYS_MS[1]);
    expect(await caught).toBeInstanceOf(SyntaxError);
    expect(f).toHaveBeenCalledTimes(1 + SUBMIT_RETRY_DELAYS_MS.length);
  });
  it("does not resend a refusal (400), and never without a key", async () => {
    const f400 = vi.fn(async () => status(400));
    vi.stubGlobal("fetch", f400);
    await submitDag(body("k3"));
    expect(f400).toHaveBeenCalledTimes(1);
    const f503 = vi.fn(async () => status(503));
    vi.stubGlobal("fetch", f503);
    await submitDag(body());
    expect(f503).toHaveBeenCalledTimes(1);
  });
});

describe("refusalKind (E2)", () => {
  const fail = (error_code: string, message = "") => ({ ok: false as const, error_code, message });
  it("names the three refusals the run table makes, by code", () => {
    expect(refusalKind(fail("RUN_ACTIVE"))).toBe("RUN_ACTIVE");
    expect(refusalKind(fail("RUN_RECORD_FAILED"))).toBe("RUN_RECORD_FAILED");
    expect(refusalKind(fail("STALE_TAB_VERSION"))).toBe("STALE_TAB_VERSION");
  });
  it("never reads the wording: a message that quotes a code is not that refusal", () => {
    expect(refusalKind(fail("RUNTIME_ERROR", "[RUN_ACTIVE] 该流程已有运行在进行"))).toBe("other");
    expect(refusalKind(fail("INVALID_DAG"))).toBe("other");
  });
  it("the 409 body keeps the active run's group when the backend names it", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => ({
      ok: false, status: 409,
      json: async () => ({ ok: false, error_code: "RUN_ACTIVE", message: "m", codes: ["RUN_ACTIVE"], job_group_id: "jg-9" }),
    }) as Response));
    const res = await submitDag(body("k"));
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.job_group_id).toBe("jg-9");
  });
});
