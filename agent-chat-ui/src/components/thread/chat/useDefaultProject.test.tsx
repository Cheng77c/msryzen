// A new conversation without a project gets the last-used (else the only) project.
import { renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { LAST_WORKSPACE_KEY } from "../workspace-gate";
import { useDefaultProject } from "./useDefaultProject";

const meta = vi.hoisted(() => ({ projects: [] as { path: string }[] }));
vi.mock("@/providers/Thread", () => ({ useThreads: () => ({ listMeta: { totals: {}, projects: meta.projects } }) }));

function run(over: Partial<Parameters<typeof useDefaultProject>[0]> = {}) {
  const setWorkspace = vi.fn(async () => {});
  renderHook(() =>
    useDefaultProject({ threadId: "t1", chatStarted: false, loaded: true, workspace: null, setWorkspace, ...over }),
  );
  return setWorkspace;
}

beforeEach(() => {
  window.localStorage.clear();
  meta.projects = [];
});

describe("useDefaultProject", () => {
  it("selects the only registered project", async () => {
    meta.projects = [{ path: "C:\\Users\\x\\Topdown" }];
    const set = run();
    await waitFor(() => expect(set).toHaveBeenCalledWith("C:\\Users\\x\\Topdown"));
  });

  it("prefers the project chosen last time", async () => {
    meta.projects = [{ path: "/a" }, { path: "/b" }];
    window.localStorage.setItem(LAST_WORKSPACE_KEY, "/b");
    const set = run();
    await waitFor(() => expect(set).toHaveBeenCalledWith("/b"));
  });

  it("leaves the choice to the user when several projects and no earlier choice", () => {
    meta.projects = [{ path: "/a" }, { path: "/b" }];
    expect(run()).not.toHaveBeenCalled();
  });

  it("does nothing once a project is set, the chat started, or the config is not loaded", () => {
    meta.projects = [{ path: "/a" }];
    expect(run({ workspace: "/x" })).not.toHaveBeenCalled();
    expect(run({ chatStarted: true })).not.toHaveBeenCalled();
    expect(run({ loaded: false })).not.toHaveBeenCalled();
  });

  it("sends no workspace request in demo mode or while that is unknown (the backend answers 403)", () => {
    meta.projects = [{ path: "/a" }];
    window.localStorage.setItem(LAST_WORKSPACE_KEY, "/a");
    expect(run({ demoMode: true })).not.toHaveBeenCalled();
    expect(run({ demoMode: null })).not.toHaveBeenCalled();
  });

  it("still picks the project once a plain deployment is confirmed", async () => {
    meta.projects = [{ path: "/a" }];
    const set = run({ demoMode: false });
    await waitFor(() => expect(set).toHaveBeenCalledWith("/a"));
  });
});
