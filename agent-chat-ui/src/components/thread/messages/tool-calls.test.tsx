import { act, cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { AIMessage, ToolMessage } from "@langchain/langgraph-sdk";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ArtifactProvider } from "@/components/thread/artifact";
import { JobOpenProvider } from "@/components/thread/chat/job-open-context";
import { LANG_STORAGE_KEY, LangProvider } from "@/i18n";
import { emitCustomEvent } from "@/providers/agui/custom-events";
import {
  deriveToolStatus,
  getUiBlock,
  groupToolRuns,
  shouldHideToolResult,
  ToolCalls,
  ToolResult,
  ToolRunRow,
  type ToolRun,
} from "./tool-calls";

afterEach(() => {
  cleanup();
  window.localStorage.clear();
});

function toolMessage(content: string, overrides: Partial<ToolMessage> = {}): ToolMessage {
  return {
    type: "tool",
    id: "message-1",
    name: "create_artifact",
    tool_call_id: "call-1",
    content,
    ...overrides,
  } as ToolMessage;
}

function call(
  name: string,
  args: Record<string, unknown>,
  id: string,
): NonNullable<AIMessage["tool_calls"]>[number] {
  return { name, args, id, type: "tool_call" };
}

function run(status: ToolRun["status"], name: string, id: string): ToolRun {
  return { call: call(name, {}, id), status };
}

describe("ToolResult", () => {
  it("stays visible when tool-call chrome is hidden if it contains an artifact", () => {
    const artifactMessage = toolMessage(
      JSON.stringify({
        ok: true,
        kind: "artifact",
        data: {
          artifact_id: "artifact-1",
          title: "Visible artifact",
        },
      }),
    );

    expect(shouldHideToolResult(artifactMessage, true)).toBe(false);
    expect(shouldHideToolResult(toolMessage("ordinary output"), true)).toBe(
      true,
    );
  });

  // 原用例断言页面上有写死的英文 "Tool Result:"。那张卡片是本轨道要去掉的东西，
  // 所以改为断言它不再出现，并且结果本身仍在（收在展开区里）。
  it("孤儿结果单独一行，不再出现写死的英文标题", async () => {
    const user = userEvent.setup();
    render(<ToolResult message={toolMessage("ordinary output")} />);

    expect(screen.queryByText(/Tool Result/)).not.toBeInTheDocument();
    expect(screen.queryByText("create_artifact")).not.toBeInTheDocument();
    expect(screen.getByText("创建产物")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "展开详情" }));
    expect(screen.getByText("ordinary output")).toBeInTheDocument();
  });

  it("对应调用已经在工具行里显示时不再重复渲染", () => {
    const { container } = render(
      <ToolResult
        message={toolMessage("ordinary output")}
        callShownInline
      />,
    );
    expect(container).toBeEmptyDOMElement();
  });

  it("renders an artifact descriptor as a card", () => {
    const content = JSON.stringify({
      ok: true,
      kind: "artifact",
      data: {
        artifact_id: "artifact-1",
        version: 1,
        title: "Result image",
        kind: "image",
        mime: "image/png",
        bytes: 2048,
        sha256: "abc",
        url: "/artifacts/artifact-1?version=1",
      },
    });
    render(
      <ArtifactProvider>
        <ToolResult message={toolMessage(content)} />
      </ArtifactProvider>,
    );

    expect(
      screen.getByRole("button", { name: "打开 Result image" }),
    ).toBeInTheDocument();
    expect(screen.queryByText("artifact_id")).not.toBeInTheDocument();
  });
});

describe("deriveToolStatus", () => {
  it("没有结果时是进行中；待批准的工具是待批准", () => {
    expect(deriveToolStatus(undefined, false)).toBe("running");
    expect(deriveToolStatus(undefined, true)).toBe("awaitingApproval");
  });

  it("失败只读 status：正文里的 ok:false 与 Error: 文本都不单独判失败", () => {
    expect(
      deriveToolStatus(toolMessage("whatever", { status: "error" }), false),
    ).toBe("error");
    expect(
      deriveToolStatus(toolMessage('{"ok": false, "error_code": "X", "message": "m", "next_step": "n"}'), false),
    ).toBe("success");
    expect(deriveToolStatus(toolMessage("Error: no such file"), false)).toBe("success");
  });

  it("其余有结果的都算已完成", () => {
    expect(deriveToolStatus(toolMessage("     1\tline"), false)).toBe("success");
    expect(deriveToolStatus(toolMessage('{"ok": true}'), false)).toBe("success");
  });
});

describe("成组", () => {
  it("只把连续、同类、同为成功的调用并成一组", () => {
    const groups = groupToolRuns([
      run("success", "read_file", "a"),
      run("success", "read_file", "b"),
      run("success", "file_search", "c"),
    ]);
    expect(groups.map((g) => g.length)).toEqual([2, 1]);
  });

  it("失败与待批准不并进成功组", () => {
    const groups = groupToolRuns([
      run("success", "read_file", "a"),
      run("error", "read_file", "b"),
      run("awaitingApproval", "read_file", "c"),
    ]);
    expect(groups.map((g) => g.length)).toEqual([1, 1, 1]);
  });

  it("认不出的工具各归各，不因为都叫「执行操作」而混成一组", () => {
    const groups = groupToolRuns([
      run("success", "brand_new_a", "a"),
      run("success", "brand_new_b", "b"),
    ]);
    expect(groups.map((g) => g.length)).toEqual([1, 1]);
  });
});

describe("ToolCalls", () => {
  it("一次调用一行：显示动作名与摘要，不显示函数名与调用编号", () => {
    render(
      <ToolCalls
        toolCalls={[call("read_file", { file_path: "runs/summary.tsv" }, "call-1")]}
      />,
    );

    expect(screen.getByText("读取文件")).toBeInTheDocument();
    expect(screen.getByText("summary.tsv")).toBeInTheDocument();
    expect(screen.queryByText("read_file")).not.toBeInTheDocument();
    expect(screen.queryByText("call-1")).not.toBeInTheDocument();
  });

  it("展开后才出现参数、结果与调用编号", async () => {
    const user = userEvent.setup();
    render(
      <ToolCalls
        toolCalls={[call("read_file", { file_path: "a.txt" }, "call-1")]}
        results={{ "call-1": toolMessage("     1\ta\n     2\tb", { name: "read_file" }) }}
      />,
    );

    await user.click(screen.getByRole("button", { name: "展开详情" }));
    expect(screen.getByText("file_path")).toBeInTheDocument();
    expect(screen.getByText("call-1")).toBeInTheDocument();
  });

  it("四态各有状态文字，不靠颜色单独区分", () => {
    render(
      <ToolCalls
        toolCalls={[
          call("read_file", {}, "c1"),
          call("write_file", {}, "c2"),
          call("bash", {}, "c3"),
          call("file_delete", {}, "c4"),
        ]}
        results={{
          c2: toolMessage("ok", { name: "write_file" }),
          c3: toolMessage("boom", { name: "bash", status: "error" }),
        }}
        awaitingApprovalTools={["file_delete"]}
      />,
    );

    expect(screen.getByText("进行中")).toBeInTheDocument();
    expect(screen.getByText("已完成")).toBeInTheDocument();
    expect(screen.getByText("失败")).toBeInTheDocument();
    expect(screen.getByText("待批准")).toBeInTheDocument();
  });

  it("成功的数量显示在行上：读取行数、搜索命中数", () => {
    render(
      <ToolCalls
        toolCalls={[
          call("read_file", { file_path: "a.txt" }, "c1"),
          call("file_search", { pattern: "*.mzML" }, "c2"),
        ]}
        results={{
          c1: toolMessage("     1\ta\n     2\tb\n     3\tc", { name: "read_file" }),
          c2: toolMessage("a.mzML\nb.mzML", { name: "file_search" }),
        }}
      />,
    );

    expect(screen.getByText("已读取 3 行")).toBeInTheDocument();
    expect(screen.getByText("找到 2 个文件")).toBeInTheDocument();
  });

  it("成组按动作类别：两次读取成组，搜索另列（预览稿把它们混在一起是错的）", () => {
    render(
      <ToolCalls
        toolCalls={[
          call("read_file", { file_path: "a.txt" }, "c1"),
          call("read_file", { file_path: "b.txt" }, "c2"),
          call("file_search", { pattern: "*.tsv" }, "c3"),
        ]}
        results={{
          c1: toolMessage("     1\ta", { name: "read_file" }),
          c2: toolMessage("     1\tb", { name: "read_file" }),
          c3: toolMessage("x.tsv", { name: "file_search" }),
        }}
      />,
    );

    expect(screen.getByText("读取文件 · 2 次")).toBeInTheDocument();
    expect(screen.queryByText("搜索文件 · 3 次")).not.toBeInTheDocument();
    expect(screen.getByText("搜索文件")).toBeInTheDocument();
    // 组内两行仍各自可以展开。
    expect(screen.getAllByRole("button", { name: "展开详情" })).toHaveLength(3);
  });

  it("待批准行能到达真正的审批入口", async () => {
    const user = userEvent.setup();
    render(
      <div>
        <ToolCalls
          toolCalls={[call("file_delete", { file_path: "a.txt" }, "c1")]}
          awaitingApprovalTools={["file_delete"]}
        />
        <button data-testid="approval-approve">批准</button>
      </div>,
    );

    await user.click(screen.getByRole("button", { name: "前往审批" }));
    expect(screen.getByTestId("approval-approve")).toHaveFocus();
  });

  it("没有登记显示名的工具回退为「执行操作」，不显示函数名", () => {
    const { container } = render(
      <ToolCalls toolCalls={[call("brand_new_tool", { x: 1 }, "c1")]} />,
    );

    expect(within(container).getByText("执行操作")).toBeInTheDocument();
    expect(screen.queryByText(/brand_new_tool/)).not.toBeInTheDocument();
  });
});

// ── m10-b：`ui_block` 分支 ────────────────────────────────────────────────────
//
// 接在产物卡片同一个位置、同一个模式。tool-viz 定下的默认渲染路径一行不动，
// 这几条钉的就是「不动」这件事。

function uiBlockMessage(
  data: unknown,
  message = "q<=0.01 的 target PSM 共 12,483 条",
): ToolMessage {
  return toolMessage(
    JSON.stringify({ ok: true, kind: "ui_block", message, data }),
    { name: "report_metrics" },
  );
}

const METRIC_BLOCK = {
  block_version: 1,
  component: "metric_grid",
  props: { metrics: [{ label: "target PSM", value: 12483 }] },
};

describe("ui_block", () => {
  it("认得信封，拿得到 data 与 message", () => {
    const block = getUiBlock(uiBlockMessage(METRIC_BLOCK));
    expect(block?.data).toEqual(METRIC_BLOCK);
    expect(block?.message).toContain("12,483");
  });

  it("别的 kind 与纯文本一概不认", () => {
    expect(getUiBlock(toolMessage("ordinary output"))).toBeUndefined();
    expect(
      getUiBlock(toolMessage(JSON.stringify({ ok: true, kind: "plan", data: {} }))),
    ).toBeUndefined();
    expect(getUiBlock(toolMessage("Error: boom"))).toBeUndefined();
  });

  it("隐藏工具调用时不跟着被藏掉——藏的是过程，不是结论", () => {
    expect(shouldHideToolResult(uiBlockMessage(METRIC_BLOCK), true)).toBe(false);
    expect(shouldHideToolResult(toolMessage("ordinary output"), true)).toBe(true);
  });

  it("渲染成目录里那个组件，即便这次调用已经在行里显示过", () => {
    render(
      <ToolResult
        message={uiBlockMessage(METRIC_BLOCK)}
        callShownInline
      />,
    );
    expect(screen.getByTestId("ui-block")).toHaveAttribute(
      "data-component",
      "metric_grid",
    );
    expect(screen.getByText("12,483")).toBeInTheDocument();
  });

  it("props 写坏走降级卡，不是白屏", () => {
    render(
      <ToolResult
        message={uiBlockMessage({ component: "callout", props: { title: 42 } })}
      />,
    );
    expect(screen.getByTestId("block-fallback")).toBeInTheDocument();
  });

  it("默认渲染路径不受影响：普通结果仍是原来那一行", () => {
    render(<ToolResult message={toolMessage("ordinary output")} />);
    expect(screen.queryByTestId("ui-block")).toBeNull();
    expect(screen.queryByTestId("block-fallback")).toBeNull();
  });

  it("deriveToolStatus 只读 status，不解析信封", () => {
    expect(deriveToolStatus(toolMessage("{}", { status: "error" }), false)).toBe("error");
    expect(deriveToolStatus(toolMessage('{"ok": false, "error_code": "X"}'), false)).toBe(
      "success",
    );
    expect(deriveToolStatus(toolMessage("Error: boom"), false)).toBe("success");
    expect(deriveToolStatus(toolMessage("plain text"), false)).toBe("success");
    expect(deriveToolStatus(uiBlockMessage(METRIC_BLOCK), false)).toBe("success");
    expect(deriveToolStatus(undefined, true)).toBe("awaitingApproval");
  });
});

describe("tool_progress, backgrounded handoff, and subagent_result", () => {
  it("routes tool_progress by tool_call_id for subagent, bash (max 20 lines), and workflow", () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "zh");
    render(
      <LangProvider>
        <ToolCalls
          toolCalls={[
            call("task", { profile: "integrate_tool", tool_name: "toppic" }, "tc-sub"),
            call("bash", { commands: "seq 30" }, "tc-bash"),
            call("run_workflow", {}, "tc-wf"),
          ]}
        />
      </LangProvider>,
    );

    act(() => {
      emitCustomEvent({
        event: "tool_progress",
        tool_call_id: "tc-sub",
        job_id: "task-1",
        job_kind: "subagent",
        round: 3,
        max_rounds: 30,
        latest_tool: "register_toolpack",
        latest_status: "ok",
      });
      emitCustomEvent({
        event: "tool_progress",
        tool_call_id: "tc-bash",
        job_id: "bash-1",
        job_kind: "bash",
        message: Array.from({ length: 25 }, (_, i) => `line-${i + 1}`).join("\n"),
      });
      emitCustomEvent({
        event: "tool_progress",
        tool_call_id: "tc-wf",
        job_id: "wf-1",
        job_kind: "workflow",
        steps_finished: 2,
        steps_total: 5,
        steps_running: [{ tool: "TopFD", log_progress_percent: 40 }],
      });
      emitCustomEvent({
        event: "tool_progress",
        tool_call_id: "tc-other",
        job_id: "other-1",
        job_kind: "subagent",
        round: 9,
        latest_tool: "bash",
        latest_status: "ok",
      });
    });

    const lines = screen.getAllByTestId("tool-progress-line");
    expect(lines.map((el) => el.textContent)).toEqual([
      "第 3 轮 · register_toolpack · ok",
      "已完成 2/5 步 · 进行中：TopFD (40%)",
    ]);
    expect(screen.queryByText(/第 9 轮/)).toBeNull();

    const bashTail = screen.getByTestId("tool-progress-bash").textContent ?? "";
    expect(bashTail.split("\n")).toHaveLength(20);
    expect(bashTail).not.toContain("line-5\n");
    expect(bashTail).toContain("line-6");
    expect(bashTail).toContain("line-25");
  });

  it("replaces live progress with backgrounded notice when receipt has backgrounded_at", () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "zh");
    const bgReceipt = JSON.stringify({
      ok: true,
      status: "background",
      job_ref: { id: "sub-99", kind: "subagent" },
      log: ".msryzen/runs/sub-99/output.log",
      wake: true,
      backgrounded_at: "2026-11-25T10:00:00Z",
      message: "Moved to background",
      next: {},
    });
    const { rerender } = render(
      <LangProvider>
        <ToolCalls toolCalls={[call("task", { profile: "integrate_tool" }, "tc-bg")]} />
      </LangProvider>,
    );
    act(() => {
      emitCustomEvent({
        event: "tool_progress",
        tool_call_id: "tc-bg",
        job_kind: "subagent",
        round: 2,
        latest_tool: "bash",
        latest_status: "ok",
      });
    });
    expect(screen.getByTestId("tool-progress-line")).toHaveTextContent("第 2 轮");

    rerender(
      <LangProvider>
        <ToolCalls
          toolCalls={[call("task", { profile: "integrate_tool" }, "tc-bg")]}
          results={{ "tc-bg": toolMessage(bgReceipt, { tool_call_id: "tc-bg", name: "task" }) }}
        />
      </LangProvider>,
    );
    expect(screen.queryByTestId("tool-progress-line")).toBeNull();
    expect(screen.getByTestId("tool-backgrounded")).toHaveTextContent("已转入后台");
  });

  it("opens JobsTab targeted at job_ref.id when backgrounded link is clicked", async () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "zh");
    const user = userEvent.setup();
    const openJob = vi.fn();
    const bgReceipt = JSON.stringify({
      ok: true,
      status: "background",
      job_ref: { id: "sub-99", kind: "subagent" },
      backgrounded_at: "2026-11-25T10:00:00Z",
    });
    render(
      <LangProvider>
        <JobOpenProvider value={openJob}>
          <ToolCalls
            toolCalls={[call("task", { profile: "integrate_tool" }, "tc-jump")]}
            results={{ "tc-jump": toolMessage(bgReceipt, { tool_call_id: "tc-jump", name: "task" }) }}
          />
        </JobOpenProvider>
      </LangProvider>,
    );

    await user.click(screen.getByTestId("tool-backgrounded-link"));
    expect(openJob).toHaveBeenCalledWith("sub-99");
  });

  it("renders subagent_result status card only for integrate_tool receipts with data.status", () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "zh");
    const integrateReady = JSON.stringify({
      ok: true,
      kind: "subagent_result",
      data: { status: "ready_to_register", tool_name: "toppic", questions: [] },
    });
    const integrateQuestions = JSON.stringify({
      ok: true,
      kind: "subagent_result",
      data: {
        status: "needs_user",
        tool_name: "msfragger",
        questions: [{ question: "q1" }, { question: "q2" }],
      },
    });
    const investigateOnly = JSON.stringify({
      ok: true,
      kind: "subagent_result",
      data: { summary: "Found 3 files", findings: [], iterations: 2, stopped_by: "done" },
    });

    render(
      <LangProvider>
        <ToolCalls
          toolCalls={[
            call("task", { profile: "integrate_tool", tool_name: "toppic" }, "tc-r1"),
            call("task", { profile: "integrate_tool", tool_name: "msfragger" }, "tc-r2"),
            call("task", { profile: "investigate" }, "tc-inv"),
          ]}
          results={{
            "tc-r1": toolMessage(integrateReady, { tool_call_id: "tc-r1", name: "task" }),
            "tc-r2": toolMessage(integrateQuestions, { tool_call_id: "tc-r2", name: "task" }),
            "tc-inv": toolMessage(investigateOnly, { tool_call_id: "tc-inv", name: "task" }),
          }}
        />
      </LangProvider>,
    );

    const cards = screen.getAllByTestId("subagent-result-card");
    expect(cards).toHaveLength(2);
    expect(cards[0]).toHaveAttribute("data-status", "ready_to_register");
    expect(cards[0]).toHaveTextContent("toppic");
    expect(cards[1]).toHaveAttribute("data-status", "needs_user");
    expect(cards[1]).toHaveTextContent("2");
  });

  it("clears stale tool_progress immediately when a reused ToolRunRow switches toolCallId", () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "zh");
    const run1: ToolRun = { call: call("task", { profile: "integrate_tool" }, "tc-1"), status: "running" };
    const run2: ToolRun = { call: call("task", { profile: "integrate_tool" }, "tc-2"), status: "running" };

    const { rerender } = render(
      <LangProvider>
        <ToolRunRow run={run1} />
      </LangProvider>,
    );

    act(() => {
      emitCustomEvent({
        event: "tool_progress",
        tool_call_id: "tc-1",
        job_kind: "subagent",
        round: 2,
        latest_tool: "bash",
        latest_status: "ok",
      });
    });
    expect(screen.getByTestId("tool-progress-line")).toHaveTextContent("第 2 轮 · bash · ok");

    rerender(
      <LangProvider>
        <ToolRunRow run={run2} />
      </LangProvider>,
    );
    expect(screen.queryByTestId("tool-progress-line")).toBeNull();

    // Switching back to tc-1 must not resurrect previously cleared state.
    rerender(
      <LangProvider>
        <ToolRunRow run={run1} />
      </LangProvider>,
    );
    expect(screen.queryByTestId("tool-progress-line")).toBeNull();
  });
});
