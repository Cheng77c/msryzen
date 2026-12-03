import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { fetchDirListing } from "@/components/thread/shell/tabs/lib/list-dir";
import { useWorkspaceFile } from "@/components/thread/shell/tabs/lib/useWorkspaceFile";
import { fetchGoal } from "./goal-api";
import { useThreadConfig } from "@/hooks/useThreadConfig";

afterEach(() => vi.unstubAllGlobals());

describe("server refusal reasons", () => {
  it("directory listing keeps detail", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ detail: "directory refused" }), { status: 403 })));
    await expect(fetchDirListing("/x")).rejects.toThrow("directory refused");
  });
  it("workspace preview keeps detail and status", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ detail: "file refused" }), { status: 403 })));
    const { result } = renderHook(() => useWorkspaceFile("t", "/x"));
    await waitFor(() => expect(result.current.error).toBe("file refused"));
    expect(result.current.errorStatus).toBe(403);
  });
  it.each(["error", "detail"])("goal keeps %s", async (field) => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ [field]: "access refused" }), { status: 403 })));
    await expect(fetchGoal("t")).rejects.toThrow("access refused");
  });
  it.each(["setWorkspace", "addDataRoot"] as const)("%s keeps detail", async (method) => {
    vi.stubGlobal("fetch", vi.fn(async (_url: unknown, init?: RequestInit) =>
      new Response(JSON.stringify(init?.method ? { detail: "path refused" } : {}), { status: init?.method ? 403 : 200 })));
    const { result } = renderHook(() => useThreadConfig("t"));
    await act(async () => { await expect(result.current[method]("/x")).rejects.toThrow("path refused"); });
  });
});
