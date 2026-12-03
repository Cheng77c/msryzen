// P5-W2: the front-end half of the PATCH /graph-docs contract. Every PATCH fixture the backend's
// golden test pinned is read by the real client (patchGraphDoc), and every op the client builds is
// allowed by the request schema.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { patchGraphDoc } from "@/lib/graph-doc";
import { toWire, type QueuedOp } from "@/lib/graph-doc-ops";
import { answer, only, validate } from "./load";

beforeEach(() => vi.unstubAllGlobals());
afterEach(() => vi.unstubAllGlobals());

const patches = () => only("graph-docs").filter((f) => f.request?.method === "PATCH");

describe("PATCH /graph-docs", () => {
  it("has the four answers pinned", () => {
    expect(patches().map((f) => f.status).sort()).toEqual([200, 400, 409, 503]);
  });

  it.each(patches().map((f) => [f.id, f] as const))("%s: the answer is read as the client acts on it", async (_id, f) => {
    vi.stubGlobal("fetch", vi.fn(answer(f)));
    const got = await patchGraphDoc(JSON.stringify(f.request!.body));
    expect(got.status).toBe(f.status);
    if (f.status === 200) {
      expect(got.kind).toBe("ok");
      expect(got.answer).toMatchObject({ version: f.response.version, applied: f.response.applied, replayed: f.response.replayed });
      expect(got.answer!.doc).toEqual(f.response.doc);
    } else if (f.status === 409) {
      expect(got.kind).toBe("conflict");
      const c = got.answer!.conflicts[0];
      expect(c).toMatchObject({ op: 0, reason: f.response.conflicts[0].reason });
      expect(got.answer!.doc).toEqual(f.response.doc);
    } else if (f.status === 400) {
      expect(f.response.code).toBe("OP_ID_CONFLICT");
      expect(got.kind).toBe("op_id_conflict");
      expect(got.detail).toBe(f.response.detail);
    } else {
      expect(got.kind).toBe("busy"); // retried unchanged
    }
  });

  it("every op the client builds is allowed by the request schema", () => {
    const ops: QueuedOp[] = [
      { kind: "set", n: 1, panel: "bottom-up", tab_id: "A", group: "graph", fields: { steps: [], positions: {} } },
      { kind: "set", n: 2, panel: "top-down", tab_id: "B", group: "meta", fields: { title: "x", title_by: "user" } },
      { kind: "create", n: 3, panel: "bottom-up", tab_id: "N", tab: { tab_id: "N", panel: "bottom-up", title: "N", origin: "user", steps: [], edges: [], positions: {}, runs: [], selection: [] } },
      { kind: "close", n: 4, panel: "bottom-up", tab_id: "A", at: "2026-10-09T00:00:00Z" },
      { kind: "reopen", n: 5, panel: "bottom-up", tab_id: "A", at: "" },
      { kind: "exclude", n: 6, panel: "bottom-up", tab_id: "A", samples: ["S1"], run: { manifest_id: "m", version: 1 } },
    ];
    const wire = ops.map((o, i) => toWire(o, `op-${i}`, { epoch: "e1", groups: { graph: 3, meta: 2 } }, { s: ["mz"] }));
    expect(validate("graph-docs-patch-request.json", { thread_id: "t", ops: wire })).toEqual([]);
    expect(wire[0]).toMatchObject({ base_rev: 3, base_epoch: "e1" });
    expect(wire[1]).toMatchObject({ base_rev: 2 });
  });
});
