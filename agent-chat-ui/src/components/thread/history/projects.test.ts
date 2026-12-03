import type { Thread } from "@langchain/langgraph-sdk";
import { afterEach, describe, expect, it } from "vitest";

import { __resetTitleOverrides, setTitleOverride } from "@/lib/session-title";

import {
  displayProjectName,
  displayThreadTitle,
  groupThreadsByProject,
  projectChoices,
  projectHints,
  projectName,
  threadFirstText,
  threadTitle,
  threadWorkspace,
} from "./projects";

const th = (id: string, workspace: string | null, updated: string) =>
  ({ thread_id: id, updated_at: updated, created_at: updated, workspace }) as unknown as Thread;

describe("groupThreadsByProject", () => {
  it("按工作区分组：项目与组内对话都从新到旧，没有工作区的进末尾「未分组」", () => {
    const groups = groupThreadsByProject([
      th("a1", "/ws/alpha", "2026-10-01T10:00:00Z"),
      th("x1", null, "2026-10-02T09:00:00Z"),
      th("b1", "/ws/beta", "2026-10-02T08:00:00Z"),
      th("a2", "/ws/alpha", "2026-10-02T11:00:00Z"),
    ]);
    expect(groups.map((g) => g.path)).toEqual(["/ws/alpha", "/ws/beta", null]);
    expect(groups[0].threads.map((t) => t.thread_id)).toEqual(["a2", "a1"]);
    expect(groups[0].name).toBe("alpha");
    expect(groups[2].threads.map((t) => t.thread_id)).toEqual(["x1"]);
  });

  it("登记过但没有对话的项目作为空组，按登记时间与有对话的项目一起排序；未分组仍在末尾；已有对话的不重复", () => {
    const reg = (path: string, added_at: string) => ({ path, added_at });
    const groups = groupThreadsByProject(
      [th("a1", "/ws/alpha", "2026-10-01T10:00:00Z"), th("x1", null, "2026-10-02T09:00:00Z")],
      [
        reg("/ws/empty", "2026-10-02T12:00:00Z"), // 刚添加：排最前
        reg("/ws/alpha", "2026-09-01T00:00:00Z"),
        reg("/other/empty", "2026-09-30T00:00:00Z"),
      ],
    );
    expect(groups.map((g) => g.path)).toEqual(["/ws/empty", "/ws/alpha", "/other/empty", null]);
    expect(groups[0].threads).toEqual([]);
    expect(groups[1].threads.map((t) => t.thread_id)).toEqual(["a1"]);
    // 空项目同样参与同名消歧
    expect(groups[0].hint).toBe("ws");
    expect(groups[2].hint).toBe("other");
  });

  it("全部都没有工作区时只有一个未分组", () => {
    const groups = groupThreadsByProject([th("x", null, "2026-10-01T00:00:00Z")]);
    expect(groups).toHaveLength(1);
    expect(groups[0].path).toBeNull();
  });

  it("Windows 路径也取最后一段当项目名；缺字段的对话算未分组", () => {
    expect(projectName("C:\\Users\\me\\蛋白组\\批次1")).toBe("批次1");
    expect(threadWorkspace({ thread_id: "z" } as unknown as Thread)).toBeNull();
  });
});

describe("同名项目消歧", () => {
  it("文件夹名相同的项目附上父目录名，不重名的为空", () => {
    const hints = projectHints(["/ws/a/data", "/ws/b/data", "/ws/solo"]);
    expect(hints.get("/ws/a/data")).toBe("a");
    expect(hints.get("/ws/b/data")).toBe("b");
    expect(hints.get("/ws/solo")).toBe("");
  });

  it("父目录也同名时再往上拼一级；Windows 路径同样处理", () => {
    const hints = projectHints(["/x/run/data", "/y/run/data", "D:\\proj\\data"]);
    expect(hints.get("/x/run/data")).toBe("x/run");
    expect(hints.get("/y/run/data")).toBe("y/run");
    expect(hints.get("D:\\proj\\data")).toBe("D:/proj");
  });

  it("分组结果带上提示", () => {
    const groups = groupThreadsByProject([
      th("a", "/p/data", "2026-10-02T00:00:00Z"),
      th("b", "/q/data", "2026-10-01T00:00:00Z"),
    ]);
    expect(groups.map((g) => [g.name, g.hint])).toEqual([["data", "p"], ["data", "q"]]);
  });
});

describe("projectChoices", () => {
  it("已有项目按最近活动在前，额外路径去重后补在末尾，空值忽略", () => {
    const choices = projectChoices(
      [th("a", "/ws/old", "2026-10-01T00:00:00Z"), th("b", "/ws/new", "2026-10-02T00:00:00Z"), th("c", null, "2026-10-03T00:00:00Z")],
      ["/ws/old", null, "/elsewhere/new"],
    );
    expect(choices.map((c) => c.path)).toEqual(["/ws/new", "/ws/old", "/elsewhere/new"]);
    expect(choices[0].hint).toBe("ws");
    expect(choices[2].hint).toBe("elsewhere");
  });
});

describe("会话标题：user > model > 首行前 60 字（与对话区同源）", () => {
  afterEach(() => __resetTitleOverrides());
  const withText = (id: string, text: string, metadata?: object) =>
    ({ thread_id: id, metadata, values: { messages: [{ type: "human", id: "m1", content: text }] } }) as unknown as Thread;

  it("没有存的标题：首行前 60 字，而不是整段原文", () => {
    const long = "字".repeat(100);
    expect(threadTitle(withText("a", `${long}\n第二行`))).toBe("字".repeat(60));
    expect(threadTitle(withText("a", "第一行\n第二行"))).toBe("第一行");
  });
  it("元数据里 model 标题优先于首行", () => {
    expect(threadTitle(withText("a", "原文", { title: "谱库迁移评估", title_by: "model" }))).toBe("谱库迁移评估");
  });
  it("改名（共享表里的 user 标题）优先于元数据里的 model 标题", () => {
    setTitleOverride("a", { title: "我的名字", title_by: "user" });
    expect(threadTitle(withText("a", "原文", { title: "模型标题", title_by: "model" }))).toBe("我的名字");
  });
  it("撤销改名后回到自动标题 / 首行", () => {
    setTitleOverride("a", null);
    expect(threadTitle(withText("a", "原文"))).toBe("原文");
  });
  it("来源不明的标题不采用", () => {
    expect(threadTitle(withText("a", "原文", { title: "不明来源" }))).toBe("原文");
  });
  it("没有任何消息时用线程 id；原文仍可取（供搜索）", () => {
    const empty = { thread_id: "zzz", values: {} } as unknown as Thread;
    expect(threadTitle(empty)).toBe("zzz");
    expect(displayThreadTitle(empty, "新对话")).toBe("新对话");
    expect(displayThreadTitle(withText("a", "正常对话"), "新对话")).toBe("正常对话");
    expect(threadFirstText(withText("a", "全文\n第二行"))).toBe("全文\n第二行");
  });

  it("displayProjectName 对演示个人工作区返回可读名称，普通项目路径返回目录名", () => {
    expect(displayProjectName("/w/.studio-demo-workspaces/84ab129f", "本次对话的工作区")).toBe(
      "本次对话的工作区",
    );
    expect(displayProjectName("C:\\w\\.studio-demo-workspaces\\84ab129f", "本次对话的工作区")).toBe(
      "本次对话的工作区",
    );
    expect(displayProjectName("/data/proteomics", "本次对话的工作区")).toBe("proteomics");
  });

  it("threadFirstText prefers display_text and skips skill_invocation", () => {
    const thread = {
      thread_id: "t-disp",
      values: {
        messages: [
          {
            type: "human",
            id: "skill-1",
            content: "# TopPIC skill card",
            additional_kwargs: { skill_invocation: "toppic" },
          },
          {
            type: "human",
            id: "u-1",
            content: "[context: user selected node n1 (toppic, COMPLETED)]\nUser prompt",
            additional_kwargs: {
              node_context: { node_id: "n1", tool: "toppic", status: "COMPLETED" },
              display_text: "User prompt",
            },
          },
        ],
      },
    } as unknown as Thread;

    expect(threadFirstText(thread)).toBe("User prompt");
    expect(threadTitle(thread)).toBe("User prompt");
  });

  it("threadFirstText and threadTitle exclude human platform_context turn blocks and keep malformed values", () => {
    const ctxOnly = {
      thread_id: "t-ctx-only",
      values: {
        messages: [
          {
            type: "human",
            id: "ctx-1",
            content: "[平台上下文，非用户输入]\ngoal summary",
            additional_kwargs: { platform_context: { v: 1, items: ["goal"] } },
          },
          {
            type: "human",
            id: "ctx-empty",
            content: "[平台上下文，非用户输入]\nempty dict",
            additional_kwargs: { platform_context: {} },
          },
        ],
      },
    } as unknown as Thread;
    expect(threadFirstText(ctxOnly)).toBe("");
    expect(threadTitle(ctxOnly)).toBe("t-ctx-only");

    const ctxThenUser = {
      thread_id: "t-ctx-user",
      values: {
        messages: [
          {
            type: "human",
            id: "ctx-1",
            content: "[平台上下文，非用户输入]\ngoal summary",
            additional_kwargs: { platform_context: { v: 1, items: ["goal"] } },
          },
          {
            type: "human",
            id: "u-1",
            content: "Actual user prompt",
            additional_kwargs: {},
          },
        ],
      },
    } as unknown as Thread;
    expect(threadFirstText(ctxThenUser)).toBe("Actual user prompt");
    expect(threadTitle(ctxThenUser)).toBe("Actual user prompt");

    for (const malformed of [[], "raw", null]) {
      const thread = {
        thread_id: "t-ctx-bad",
        values: {
          messages: [
            {
              type: "human",
              id: "ctx-bad",
              content: "Malformed platform_context stays searchable",
              additional_kwargs: { platform_context: malformed },
            },
          ],
        },
      } as unknown as Thread;
      expect(threadFirstText(thread)).toBe("Malformed platform_context stays searchable");
      expect(threadTitle(thread)).toBe("Malformed platform_context stays searchable");
    }
  });
});
