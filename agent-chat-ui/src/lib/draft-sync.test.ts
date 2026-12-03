import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { deleteSnapshot, fetchSnapshot, saveSnapshot } from "./draft-sync";

const okJson = (body: unknown) =>
  Promise.resolve({
    ok: true,
    json: () => Promise.resolve(body),
  } as Response);

const notOk = () =>
  Promise.resolve({
    ok: false,
    json: () => Promise.resolve({}),
  } as Response);

describe("fetchSnapshot", () => {
  const fetchMock = vi.fn();

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
  });
  afterEach(() => vi.unstubAllGlobals());

  it("returns snapshot on 200", async () => {
    const snap = {
      panel: "top-down" as const,
      steps: [{ step_id: "a", tool: "x" }],
      edges: [],
      updated_at: "t1",
    };
    fetchMock.mockReturnValueOnce(okJson({ snapshot: snap }));
    const result = await fetchSnapshot("thr-1", "top-down");
    expect(result).toEqual(snap);
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/dag-snapshots?thread_id=thr-1&panel=top-down",
      { cache: "no-store" },
    );
  });

  it("returns null when server returns null snapshot", async () => {
    fetchMock.mockReturnValueOnce(okJson({ snapshot: null }));
    expect(await fetchSnapshot("thr-1", "bottom-up")).toBeNull();
  });

  it("returns null on non-2xx", async () => {
    fetchMock.mockReturnValueOnce(notOk());
    expect(await fetchSnapshot("thr-1", "top-down")).toBeNull();
  });

  it("url-encodes thread id", async () => {
    fetchMock.mockReturnValueOnce(okJson({ snapshot: null }));
    await fetchSnapshot("thr/with space", "top-down");
    expect(fetchMock.mock.calls[0][0]).toBe(
      "/api/dag-snapshots?thread_id=thr%2Fwith%20space&panel=top-down",
    );
  });
});

describe("saveSnapshot", () => {
  const fetchMock = vi.fn();

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
  });
  afterEach(() => vi.unstubAllGlobals());

  it("POSTs with default source=user and returns body", async () => {
    fetchMock.mockReturnValueOnce(okJson({ ok: true, updated_at: "t2" }));
    const res = await saveSnapshot(
      "thr-1",
      "top-down",
      { steps: [{ step_id: "a", tool: "x" }], edges: [], selection: ["a"] },
    );
    expect(res).toEqual({ ok: true, updated_at: "t2" });
    const body = JSON.parse(
      (fetchMock.mock.calls[0][1] as RequestInit).body as string,
    );
    expect(body).toEqual({
      thread_id: "thr-1",
      panel: "top-down",
      steps: [{ step_id: "a", tool: "x" }],
      edges: [],
      selection: ["a"],
      source: "user",
    });
  });

  it("forwards source=agent", async () => {
    fetchMock.mockReturnValueOnce(okJson({ ok: true, updated_at: "t3" }));
    await saveSnapshot("thr-1", "bottom-up", { steps: [], edges: [] }, "agent");
    const body = JSON.parse(
      (fetchMock.mock.calls[0][1] as RequestInit).body as string,
    );
    expect(body.source).toBe("agent");
  });

  it("defaults missing arrays to []", async () => {
    fetchMock.mockReturnValueOnce(okJson({ ok: true, updated_at: "t" }));
    await saveSnapshot("thr-1", "top-down", {} as never);
    const body = JSON.parse(
      (fetchMock.mock.calls[0][1] as RequestInit).body as string,
    );
    expect(body.steps).toEqual([]);
    expect(body.edges).toEqual([]);
    expect(body.selection).toEqual([]);
  });

  it("returns ok:false when server errors", async () => {
    fetchMock.mockReturnValueOnce(notOk());
    expect(
      await saveSnapshot("thr-1", "top-down", { steps: [], edges: [] }),
    ).toEqual({ ok: false });
  });
});

describe("deleteSnapshot", () => {
  const fetchMock = vi.fn();

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
  });
  afterEach(() => vi.unstubAllGlobals());

  it("returns true when server reports deleted", async () => {
    fetchMock.mockReturnValueOnce(okJson({ ok: true, deleted: true }));
    expect(await deleteSnapshot("thr-1", "top-down")).toBe(true);
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/dag-snapshots?thread_id=thr-1&panel=top-down",
      { method: "DELETE" },
    );
  });

  it("returns false when server reports not-deleted", async () => {
    fetchMock.mockReturnValueOnce(okJson({ ok: true, deleted: false }));
    expect(await deleteSnapshot("thr-1", "top-down")).toBe(false);
  });

  it("returns false on non-2xx", async () => {
    fetchMock.mockReturnValueOnce(notOk());
    expect(await deleteSnapshot("thr-1", "bottom-up")).toBe(false);
  });
});
