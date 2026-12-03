import { afterEach, describe, expect, it, vi } from "vitest";

import {
  addOwnedThread,
  loadOwnedThreads,
  MAX_OWNED_THREADS,
  OWNED_THREADS_HEADER,
  OWNED_THREADS_KEY,
  parseOwnedThreadsHeader,
  subscribeOwnedThreads,
} from "./owned-threads";

afterEach(() => {
  vi.restoreAllMocks();
  window.localStorage.clear();
});

describe("owned-threads", () => {
  it("returns an empty list when localStorage is empty or malformed", () => {
    expect(loadOwnedThreads()).toEqual([]);

    window.localStorage.setItem(OWNED_THREADS_KEY, "{not-json");
    expect(loadOwnedThreads()).toEqual([]);

    window.localStorage.setItem(OWNED_THREADS_KEY, JSON.stringify({ id: "a" }));
    expect(loadOwnedThreads()).toEqual([]);

    window.localStorage.setItem(OWNED_THREADS_KEY, JSON.stringify(["", 123, "a", "a", "b"]));
    expect(loadOwnedThreads()).toEqual(["a", "b"]);
  });

  it("returns an empty list and does not throw when localStorage throws", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("SecurityError");
    });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("SecurityError");
    });

    expect(loadOwnedThreads()).toEqual([]);
    expect(() => addOwnedThread("t-1")).not.toThrow();
    expect(loadOwnedThreads()).toEqual([]);
  });

  it("records unique non-empty thread ids capped at 50 most recent", () => {
    expect(MAX_OWNED_THREADS).toBe(50);
    expect(addOwnedThread("   ")).toBe(false);
    expect(addOwnedThread("t-1")).toBe(true);
    expect(addOwnedThread("t-1")).toBe(false);
    expect(addOwnedThread("t-2")).toBe(true);
    expect(loadOwnedThreads()).toEqual(["t-2", "t-1"]);

    for (let i = 0; i < MAX_OWNED_THREADS + 10; i++) {
      addOwnedThread(`extra-${i}`, { notify: false });
    }
    const stored = loadOwnedThreads();
    expect(stored).toHaveLength(50);
    expect(stored[0]).toBe(`extra-${MAX_OWNED_THREADS + 9}`);
    expect(stored[49]).toBe("extra-10");

    window.localStorage.setItem(
      OWNED_THREADS_KEY,
      JSON.stringify(Array.from({ length: 80 }, (_, idx) => `legacy-${idx}`)),
    );
    expect(loadOwnedThreads()).toHaveLength(50);
  });

  it("notifies subscribers only when a new id is added unless notify is false", () => {
    const seen: string[] = [];
    const unsubscribe = subscribeOwnedThreads((id) => seen.push(id));

    addOwnedThread("t-silent", { notify: false });
    addOwnedThread("t-preset");
    addOwnedThread("t-preset");
    unsubscribe();
    addOwnedThread("t-after");

    expect(seen).toEqual(["t-preset"]);
  });

  it("parses the x-owned-threads request header safely", () => {
    expect(OWNED_THREADS_HEADER).toBe("x-owned-threads");
    expect([...parseOwnedThreadsHeader(null)]).toEqual([]);
    expect([...parseOwnedThreadsHeader("invalid")]).toEqual([]);
    expect([...parseOwnedThreadsHeader(JSON.stringify({ a: 1 }))]).toEqual([]);
    expect([...parseOwnedThreadsHeader(JSON.stringify(["a", "", 42, "b", "a"]))]).toEqual(["a", "b"]);
  });
});
