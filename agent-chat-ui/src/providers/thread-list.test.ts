import { describe, it, expect } from "vitest";
import { Thread } from "@langchain/langgraph-sdk";
import { filterOwnedThreads, replaceGroup, replaceThread, titled, withPlaceholderThread } from "./thread-list";

function makeThread(thread_id: string): Thread {
  return {
    thread_id,
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    state_updated_at: "2026-01-01T00:00:00Z",
    metadata: {},
    status: "idle",
    values: {},
    interrupts: {},
  };
}

describe("withPlaceholderThread", () => {
  it("prepends a placeholder when the thread is not yet present", () => {
    const existing = [makeThread("a"), makeThread("b")];
    const result = withPlaceholderThread(existing, "new");
    expect(result.map((t) => t.thread_id)).toEqual(["new", "a", "b"]);
  });

  it("is a no-op (same reference) when the thread already exists", () => {
    const existing = [makeThread("a"), makeThread("new")];
    const result = withPlaceholderThread(existing, "new");
    expect(result).toBe(existing);
  });

  it("produces a placeholder whose label falls back to the thread id", () => {
    const [placeholder] = withPlaceholderThread([], "abc");
    // ThreadList shows the first message's content, else the thread_id. An empty
    // values object must therefore have no `messages`, so the id is shown.
    expect("messages" in placeholder.values).toBe(false);
    expect(placeholder.thread_id).toBe("abc");
  });
});

describe("withPlaceholderThread with a seed (first message just sent)", () => {
  const msg = { id: "m", type: "human" as const, content: "比对 TopPIC 结果" };

  it("carries the message as title, the workspace for grouping, and a current timestamp", () => {
    const [p] = withPlaceholderThread([makeThread("a")], "new", { message: msg, workspace: "/ws/p" });
    expect(titled(p)).toBe(true);
    expect((p as unknown as { workspace: string }).workspace).toBe("/ws/p");
    expect(Date.parse(p.updated_at)).toBeGreaterThan(Date.parse("2026-01-01T00:00:00Z"));
  });

  it("replaces an untitled entry for the same id, but leaves a titled one alone", () => {
    const untitled = withPlaceholderThread([makeThread("a")], "new");
    const seeded = withPlaceholderThread(untitled, "new", { message: msg });
    expect(seeded.map((t) => t.thread_id)).toEqual(["new", "a"]);
    expect(titled(seeded[0])).toBe(true);
    expect(withPlaceholderThread(seeded, "new", { message: msg })).toBe(seeded);
  });
});

describe("replaceThread / replaceGroup", () => {
  const inWs = (id: string, ws: string | null) => ({ ...makeThread(id), workspace: ws }) as unknown as Thread;

  it("replaceThread swaps the row in by id", () => {
    const real = { ...makeThread("b"), status: "busy" } as Thread;
    const out = replaceThread([makeThread("a"), makeThread("b")], real);
    expect(out.map((t) => t.thread_id)).toEqual(["b", "a"]);
    expect(out[0].status).toBe("busy");
  });

  it("replaceGroup swaps only that group's loaded rows (null = ungrouped)", () => {
    const prev = [inWs("a1", "/p"), inWs("x1", null), inWs("b1", "/q")];
    const out = replaceGroup(prev, "/p", [inWs("a1", "/p"), inWs("a2", "/p")]);
    expect(out.map((t) => t.thread_id).sort()).toEqual(["a1", "a2", "b1", "x1"]);
    const loose = replaceGroup(prev, null, [inWs("x1", null), inWs("x2", null)]);
    expect(loose.map((t) => t.thread_id).sort()).toEqual(["a1", "b1", "x1", "x2"]);
  });
});

describe("filterOwnedThreads / titled metadata", () => {
  it("filterOwnedThreads keeps only owned non-example threads", () => {
    const threads = [makeThread("a"), makeThread("b"), makeThread("ex")];
    const filtered = filterOwnedThreads(threads, new Set(["a", "ex"]), new Set(["ex"]));
    expect(filtered.map((t) => t.thread_id)).toEqual(["a"]);
  });

  it("titled recognizes metadata stored title even before messages load", () => {
    const presetRow = {
      ...makeThread("p"),
      metadata: { title: "Synthetic demo", title_by: "user" },
    } as Thread;
    expect(titled(presetRow)).toBe(true);
    expect(titled(makeThread("plain"))).toBe(false);
  });
});
