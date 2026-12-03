import { describe, expect, it } from "vitest";

import { bucketOf, nextInBucket, summarizeRuns } from "./runOverview";

const rows = (o: Record<string, string>) =>
  new Map(Object.entries(o).map(([k, status]) => [k, { status }]));

describe("run overview", () => {
  it("reads each status the way the node card does", () => {
    expect(bucketOf("COMPLETED")).toBe("done");
    expect(bucketOf("PARTIAL")).toBe("done");   // P5-N2 C5: a fan-out part way through is not "not run"
    expect(bucketOf("RUNNING")).toBe("running");
    expect(bucketOf("CANCEL_REQUESTED")).toBe("running");
    expect(bucketOf("PENDING")).toBe("queued");
    expect(bucketOf("QUEUED")).toBe("queued");
    expect(bucketOf("FAILED")).toBe("failed");
    expect(bucketOf("SUBMIT_FAILED")).toBe("failed");
    expect(bucketOf("CANCELLED")).toBe("cancelled");
    expect(bucketOf(undefined)).toBe("idle");
    expect(bucketOf("DRAFT")).toBe("idle");
  });

  it("buckets the canvas's steps in canvas order and ignores rows of steps no longer on it", () => {
    const o = summarizeRuns(
      ["a", "b", "c", "d", "e"],
      rows({ e: "FAILED", a: "COMPLETED", c: "COMPLETED", gone: "RUNNING", b: "FAILED" }),
    );
    expect(o.anyRun).toBe(true);
    expect(o.byBucket.done).toEqual(["a", "c"]);
    expect(o.byBucket.failed).toEqual(["b", "e"]);
    expect(o.byBucket.running).toEqual([]);
    expect(o.byBucket.idle).toEqual(["d"]);
  });

  it("reports no run when none of the canvas's steps has one", () => {
    expect(summarizeRuns(["a", "b"], rows({ gone: "COMPLETED" })).anyRun).toBe(false);
    expect(summarizeRuns([], new Map()).anyRun).toBe(false);
  });

  it("selects the first step of a bucket, then the next one on each click, wrapping round", () => {
    expect(nextInBucket(["b", "e"], null)).toBe("b");
    expect(nextInBucket(["b", "e"], "x")).toBe("b");
    expect(nextInBucket(["b", "e"], "b")).toBe("e");
    expect(nextInBucket(["b", "e"], "e")).toBe("b");
    expect(nextInBucket([], "b")).toBeNull();
  });
});
