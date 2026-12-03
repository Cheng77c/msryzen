import { afterEach, describe, expect, it, vi } from "vitest";

import { cancelRunGroup, unfinishedGroups } from "./cancel-run";

afterEach(() => vi.unstubAllGlobals());

const reply = (status: number, body: unknown = {}) =>
  vi.fn(async (_url: string, _init?: RequestInit) => ({ ok: status < 300, status, json: async () => body }) as Response);

describe("cancelRunGroup", () => {
  it("posts to the group endpoint and reports how many steps were stopped", async () => {
    const f = reply(200, { ok: true, nodes_cancelled: ["n1", "n2", "n3"], task_cancelled: true });
    vi.stubGlobal("fetch", f);
    expect(await cancelRunGroup("jg 1", "why")).toEqual({ kind: "cancelled", nodesCancelled: 3 });
    expect(f.mock.calls[0][0]).toBe("/api/dag/runs/jg%201/cancel");
    expect(JSON.parse(String((f.mock.calls[0][1] as RequestInit).body))).toEqual({ reason: "why" });
  });
  it("E2: an answer that says the run belongs to another backend process is foreignOwner, not cancelled", async () => {
    vi.stubGlobal("fetch", reply(200, {
      ok: true, nodes_cancelled: [], task_cancelled: false, foreign_owner: true,
      message: "该运行由另一个后端进程执行，已登记取消请求，本进程未终止它",
    }));
    expect(await cancelRunGroup("x", "r")).toEqual({ kind: "foreignOwner" });
    // The flag has to be literally true: a missing or false flag is an ordinary cancel.
    vi.stubGlobal("fetch", reply(200, { ok: true, nodes_cancelled: ["n"], foreign_owner: false }));
    expect(await cancelRunGroup("x", "r")).toEqual({ kind: "cancelled", nodesCancelled: 1 });
  });
  it("404 is notFound, other statuses are failed with the status", async () => {
    vi.stubGlobal("fetch", reply(404));
    expect(await cancelRunGroup("x", "r")).toEqual({ kind: "notFound" });
    vi.stubGlobal("fetch", reply(500));
    expect(await cancelRunGroup("x", "r")).toEqual({ kind: "failed", status: 500 });
  });
  it("a network error is failed with no status", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("down"); }));
    expect(await cancelRunGroup("x", "r")).toEqual({ kind: "failed", status: null });
  });
  it("no answer within the timeout is a timeout, and the request is aborted", async () => {
    vi.stubGlobal("fetch", vi.fn((_u: unknown, init?: RequestInit) => new Promise((_res, rej) => {
      init?.signal?.addEventListener("abort", () => rej(new DOMException("aborted", "AbortError")));
    })));
    expect(await cancelRunGroup("x", "r", 20)).toEqual({ kind: "timeout" });
  });
});

describe("unfinishedGroups", () => {
  it("keeps runs with no finished_at, once each", () => {
    expect(unfinishedGroups([
      { job_group_id: "a", finished_at: null },
      { job_group_id: "b", finished_at: "t" },
      { job_group_id: "a", finished_at: null },
      { job_group_id: null, finished_at: null },
    ])).toEqual(["a"]);
  });
});
