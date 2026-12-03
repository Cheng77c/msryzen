import { describe, expect, it } from "vitest";

import type { NodeRunInfo } from "../../bottom-up/hooks/useDagTabStatus";
import { baseStepId, liveNodeIdsOf, liveSplitOf, shardOf, statusWithShards, withShardAggregates } from "./shards";

const run = (node_id: string, status: string, error_message: string | null = null): NodeRunInfo => ({
  node_id, status, output_files: [`/o/${node_id}.txt`], error_message, resolved_inputs: [],
});
const t = (key: string, p?: Record<string, string | number>) =>
  key === "wbv.shards.progress" ? `${p?.label} · ${p?.done}/${p?.total}` : key;

describe("shard keys", () => {
  it("parses step[shard] and leaves plain ids alone", () => {
    expect(baseStepId("rescore[pxd000001]")).toBe("rescore");
    expect(shardOf("rescore[pxd000001]")).toBe("pxd000001");
    expect(baseStepId("rescore")).toBe("rescore");
    expect(shardOf("rescore")).toBeNull();
  });
});

describe("withShardAggregates (DAG-1 / UI-3)", () => {
  const raw = new Map<string, NodeRunInfo>([
    ["rescore[a]", run("n-a", "COMPLETED")],
    ["rescore[b]", run("n-b", "FAILED", "boom: tool said no")],
    ["rescore[c]", run("n-c", "COMPLETED")],
    ["search", run("n-s", "COMPLETED")],
  ]);

  it("gives a fanned-out step a status under its own id: 3 shards, 1 failed", () => {
    const agg = withShardAggregates(raw);
    const r = agg.get("rescore")!;
    expect(r).toBeDefined();
    expect(r.status).toBe("FAILED");
    expect(r.shards).toEqual({ total: 3, done: 2, failed: 1, live: 0 });
    expect(statusWithShards("失败", r.shards, t)).toBe("失败 · 2/3");
    expect(r.error_message).toBe("boom: tool said no");
    expect(r.failures).toEqual([
      { shard: "b", node_id: "n-b", error_code: null, error_message: "boom: tool said no" },
    ]);
    expect(r.node_id).toBe("n-b"); // facts and logs open on the failed shard
  });

  it("leaves a plain step as a single run with no shard counter", () => {
    const s = withShardAggregates(raw).get("search")!;
    expect(s.status).toBe("COMPLETED");
    expect(s.shards).toBeNull();
    expect(statusWithShards("已完成", s.shards, t)).toBe("已完成");
  });

  it("collects the node ids of every shard, so a stop reaches all of them", () => {
    const live = new Map<string, NodeRunInfo>([
      ["rescore[a]", run("n-a", "RUNNING")],
      ["rescore[b]", run("n-b", "PENDING")],
      ["rescore[c]", run("n-c", "COMPLETED")],
    ]);
    const r = withShardAggregates(live).get("rescore")!;
    expect(r.status).toBe("RUNNING");
    expect(r.node_ids.sort()).toEqual(["n-a", "n-b", "n-c"]);
    expect(r.shards).toEqual({ total: 3, done: 1, failed: 0, live: 2 });
  });

  it("tells SUBMIT_FAILED shards from FAILED ones", () => {
    const m = new Map([["x[a]", run("1", "SUBMIT_FAILED")], ["x[b]", run("2", "SUBMIT_FAILED")]]);
    expect(withShardAggregates(m).get("x")!.status).toBe("SUBMIT_FAILED");
  });

  it("stop: the live node ids cover every running shard of a fanned-out step", () => {
    const live = new Map<string, NodeRunInfo>([
      ["rescore[a]", run("n-a", "RUNNING")],
      ["rescore[b]", run("n-b", "PENDING")],
      ["rescore[c]", run("n-c", "COMPLETED")],
      ["search", run("n-s", "RUNNING")],
    ]);
    expect(liveNodeIdsOf(live).sort()).toEqual(["n-a", "n-b", "n-s"]);
  });
});

describe("queued steps (N25, E1)", () => {
  const waiting = (id: string): NodeRunInfo => ({ ...run(id, "PENDING"), queued: true });

  it("a plain PENDING step that waits for room reads as queued; one that does not, does not", () => {
    const agg = withShardAggregates(new Map([["a", waiting("n-a")], ["b", run("n-b", "PENDING")]]));
    expect(agg.get("a")!.queued).toBe(true);
    expect(agg.get("b")!.queued).toBeUndefined();
  });

  it("a fanned-out step is queued only while every shard still going is waiting for room", () => {
    const allWaiting = withShardAggregates(new Map([
      ["s[a]", waiting("n1")], ["s[b]", waiting("n2")], ["s[c]", run("n3", "COMPLETED")],
    ])).get("s")!;
    expect(allWaiting.status).toBe("PENDING");
    expect(allWaiting.queued).toBe(true);
    const oneRunning = withShardAggregates(new Map([
      ["s[a]", waiting("n1")], ["s[b]", run("n2", "RUNNING")],
    ])).get("s")!;
    expect(oneRunning.status).toBe("RUNNING");
    expect(oneRunning.queued).toBeUndefined();
    const mixed = withShardAggregates(new Map([
      ["s[a]", waiting("n1")], ["s[b]", run("n2", "PENDING")],
    ])).get("s")!;
    expect(mixed.queued).toBeUndefined();
  });

  it("splits what a stop reaches into running and waiting for room", () => {
    const raw = new Map<string, NodeRunInfo>([
      ["a", run("n1", "RUNNING")], ["b", waiting("n2")], ["c", run("n3", "PENDING")],
      ["d", run("n4", "COMPLETED")], ["e", run("n5", "CANCEL_REQUESTED")],
    ]);
    expect(liveSplitOf(raw)).toEqual({ running: 3, queued: 1 });
    expect(liveNodeIdsOf(raw)).toHaveLength(4);
  });
});

describe("shards as the back end counts them (P5-N2, table C)", () => {
  const counts = (o: Partial<Record<string, number | boolean>>) =>
    ({ total: 2, total_known: true, completed: 0, failed: 0, running: 0, queued: 0, cancelled: 0, ...o }) as never;
  const shard = (id: string, status: string, state: string, c: never): NodeRunInfo =>
    ({ ...run(id, status), state, shard_counts: c });
  const tv = (key: string, p?: Record<string, string | number>) =>
    key === "wbv.shards.failedOf" ? `${p?.label} · ${p?.failed}/${p?.total}`
      : key === "wbv.shards.progress" ? `${p?.label} · ${p?.done}/${p?.total}` : key;

  it("C3: a failed step shows failed over total, the total counting a shard no node exists for yet", () => {
    const c = counts({ completed: 1, failed: 1, total: 3 });
    const agg = withShardAggregates(new Map([
      ["convert[A]", shard("n-a", "COMPLETED", "failed", c)],
      ["convert[B]", shard("n-b", "FAILED", "failed", c)],
    ])).get("convert")!;
    expect(agg.state).toBe("failed");
    expect(agg.shards).toEqual({ total: 3, done: 1, failed: 1, live: 0, backend: true });
    expect(statusWithShards("失败", agg.shards, tv as never, true)).toBe("失败 · 1/3");
  });

  it("C5: partial keeps its progress as done over total", () => {
    const c = counts({ completed: 1, total: 2 });
    const agg = withShardAggregates(new Map([["convert[A]", shard("n-a", "COMPLETED", "partial", c)]])).get("convert")!;
    expect(agg.state).toBe("partial");
    expect(statusWithShards("部分完成", agg.shards, tv as never, false)).toBe("部分完成 · 1/2");
  });

  it("C1: running and queued shards are live", () => {
    const c = counts({ running: 1, queued: 1, total: 2 });
    const agg = withShardAggregates(new Map([
      ["convert[A]", shard("n-a", "RUNNING", "running", c)],
      ["convert[B]", shard("n-b", "PENDING", "running", c)],
    ])).get("convert")!;
    expect(agg.shards).toMatchObject({ live: 2, total: 2 });
  });

  it("without counts (an older back end) the shards are counted here, as before", () => {
    const agg = withShardAggregates(new Map([
      ["convert[A]", run("n-a", "COMPLETED")], ["convert[B]", run("n-b", "FAILED")],
    ])).get("convert")!;
    expect(agg.state).toBeUndefined();
    expect(agg.shards).toEqual({ total: 2, done: 1, failed: 1, live: 0 });
    expect(statusWithShards("失败", agg.shards, tv as never, true)).toBe("失败 · 1/2");   // done/total, the old reading
  });
});
