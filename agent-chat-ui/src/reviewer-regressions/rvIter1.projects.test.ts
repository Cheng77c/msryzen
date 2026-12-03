import { describe, expect, it } from "vitest";
import {
  groupKey,
  groupThreadsByProject,
} from "@/components/thread/history/projects";

describe("rvIter1 review: ordinary project ordering", () => {
  it("未选项目的普通对话更新后仍排在项目组之后", () => {
    const threads: any[] = [
      {
        thread_id: "project-chat",
        workspace: "/work/project",
        updated_at: "2026-11-10T00:00:00Z",
      },
      {
        thread_id: "loose-chat",
        workspace: null,
        updated_at: "2026-11-11T00:00:00Z",
      },
    ];
    expect(groupThreadsByProject(threads).map((g) => g.path)).toEqual([
      "/work/project",
      null,
    ]);
  });
  it("演示运行与普通无项目对话合并在末尾默认项目，组内按最近活动排序", () => {
    const groups = groupThreadsByProject([
      {
        thread_id: "demo",
        workspace: "/work/.studio-demo-workspaces/demo",
        updated_at: "2026-11-11T00:00:00Z",
      },
      {
        thread_id: "ordinary",
        workspace: null,
        updated_at: "2026-11-12T00:00:00Z",
      },
      {
        thread_id: "project",
        workspace: "/work/project",
        updated_at: "2026-11-10T00:00:00Z",
      },
    ] as any[]);
    expect(
      groups.map((group) => group.threads.map((thread) => thread.thread_id)),
    ).toEqual([["project"], ["ordinary", "demo"]]);
    expect(new Set(groups.map(groupKey)).size).toBe(2);
  });
});
