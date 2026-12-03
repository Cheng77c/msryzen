import { describe, expect, it, vi } from "vitest";

import { createStartupTracker, reportStartupItem, whenUiInteractive } from "./startup-marks";

type Send = (node: string, item?: string, detail?: string) => Promise<unknown> | void;

function rig(opts: { probe?: () => Promise<boolean> } = {}) {
  const sent: Array<[string, string | undefined]> = [];
  const details: Array<[string, string | undefined, string | undefined]> = [];
  const send: Send = (node, item, detail) => {
    details.push([node, item, detail]);
    sent.push([node, item]);
  };
  const probe = vi.fn(opts.probe ?? (() => new Promise<boolean>(() => {})));
  const t = createStartupTracker(send, probe);
  return { t, sent, probe, details };
}

describe("startup tracker", () => {
  it("reports ui_interactive once, when the thread list first loads", () => {
    const { t, sent } = rig();
    t.report("thread_list", false);
    expect(sent).toEqual([]);
    t.report("thread_list", true);
    t.report("thread_list", true);
    expect(sent).toEqual([["ui_interactive", undefined]]);
  });

  it("reports workbench_ready exactly once, only when tools, canvas and templates have all loaded", () => {
    const { t, sent } = rig();
    t.report("tools", true);
    t.report("canvas", true);
    expect(sent.filter(([n]) => n === "workbench_ready")).toEqual([]);
    t.report("templates", true);
    t.report("templates", true);
    t.report("tools", true);
    t.report("canvas", true);
    expect(sent.filter(([n]) => n === "workbench_ready")).toEqual([["workbench_ready", undefined]]);
  });

  it("a failed load is not ready: reports workbench_failed with the item, once per item", () => {
    const { t, sent } = rig();
    t.report("tools", true);
    t.report("canvas", true);
    t.report("templates", false);
    t.report("templates", false);
    expect(sent.filter(([n]) => n === "workbench_ready")).toEqual([]);
    expect(sent.filter(([n]) => n === "workbench_failed")).toEqual([["workbench_failed", "templates"]]);
  });

  it("one failed item among successes blocks ready until that item loads", () => {
    const { t, sent } = rig();
    t.report("tools", false);
    t.report("canvas", true);
    t.report("templates", true);
    expect(sent.some(([n]) => n === "workbench_ready")).toBe(false);
    t.report("tools", true);
    expect(sent.some(([n]) => n === "workbench_ready")).toBe(true);
  });

  it("does not probe the template list before ui_interactive has been reported", () => {
    const { t, sent, probe } = rig();
    t.report("tools", true);
    t.report("canvas", true);
    expect(probe).not.toHaveBeenCalled();
    t.report("thread_list", false);
    expect(probe).not.toHaveBeenCalled();
    t.report("thread_list", true);
    expect(sent).toContainEqual(["ui_interactive", undefined]);
    expect(probe).toHaveBeenCalledTimes(1);
    t.report("tools", true);
    expect(probe).toHaveBeenCalledTimes(1);
  });

  it("a load that fails and then succeeds on retry still reports workbench_ready, once", () => {
    const { t, sent } = rig();
    t.report("thread_list", true);
    t.report("tools", true);
    t.report("templates", true);
    t.report("canvas", false);
    expect(sent.some(([n]) => n === "workbench_ready")).toBe(false);
    t.report("canvas", false); // a second failed retry: no second failure node
    t.report("canvas", true);
    t.report("canvas", true); // repeated report after ready is ignored
    expect(sent.filter(([n]) => n === "workbench_failed")).toEqual([["workbench_failed", "canvas"]]);
    expect(sent.filter(([n]) => n === "workbench_ready")).toEqual([["workbench_ready", undefined]]);
  });

  it("probes the template list once after ui_interactive, and feeds the result in", async () => {
    const { t, sent, probe } = rig({ probe: async () => true });
    t.report("thread_list", true);
    t.report("tools", true);
    t.report("canvas", true);
    expect(probe).toHaveBeenCalledTimes(1);
    await Promise.resolve();
    await Promise.resolve();
    expect(sent.some(([n]) => n === "workbench_ready")).toBe(true);
  });

  it("a failing template probe reports the failure", async () => {
    const { t, sent } = rig({ probe: async () => false });
    t.report("thread_list", true);
    t.report("tools", true);
    await Promise.resolve();
    await Promise.resolve();
    expect(sent).toContainEqual(["workbench_failed", "templates"]);
  });

  it("outside the desktop shell nothing is sent and nothing is fetched", () => {
    const probe = vi.fn(async () => true);
    const t = createStartupTracker(null, probe);
    t.report("thread_list", true);
    t.report("tools", true);
    t.report("canvas", true);
    expect(probe).not.toHaveBeenCalled();
  });

  it("a send that throws or rejects never reaches the caller", async () => {
    const t = createStartupTracker(
      () => {
        throw new Error("boom");
      },
      async () => true,
    );
    expect(() => t.report("thread_list", true)).not.toThrow();
    const t2 = createStartupTracker(() => Promise.reject(new Error("no")), async () => true);
    expect(() => t2.report("thread_list", true)).not.toThrow();
    await Promise.resolve();
  });

  it("no conversation open: canvas no_thread + tools + templates still reach workbench_ready", () => {
    const { t, sent, details } = rig();
    t.report("thread_list", true);
    t.report("canvas", true, "no_thread");
    t.report("tools", true);
    t.report("templates", true);
    expect(sent.filter(([n]) => n === "workbench_ready")).toEqual([["workbench_ready", undefined]]);
    expect(details).toContainEqual(["workbench_item", "canvas", "no_thread"]);
    expect(details).toContainEqual(["workbench_item", "tools", undefined]);
  });

  it("each item is reported once on first success (workbench_item)", () => {
    const { t, sent } = rig();
    t.report("tools", false);
    t.report("tools", true);
    t.report("tools", true);
    expect(sent.filter(([n]) => n === "workbench_item")).toEqual([["workbench_item", "tools"]]);
  });

  it("whenUiInteractive resolves only after the thread list loaded successfully", async () => {
    let done = false;
    void whenUiInteractive().then(() => { done = true; });
    reportStartupItem("thread_list", false);
    reportStartupItem("tools", true);
    await Promise.resolve();
    expect(done).toBe(false);
    reportStartupItem("thread_list", true);
    await Promise.resolve(); await Promise.resolve();
    expect(done).toBe(true);
  });
});
