/**
 * 活动段（设计稿 `docs/design/chat-activity-compact.md` §3.1–3.3）：切段规则、
 * 收起时失败仍露出、命令尾注解析与失败判定、「更新计划」展开为清单。
 */
import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { AIMessage, Message, ToolMessage } from "@langchain/langgraph-sdk";
import { afterEach, describe, expect, it } from "vitest";

import { ActivitySegment, activityReasoning, activityRuns, segmentActivity } from "./activity-segment";
import { deriveToolStatus, parseShellOutput, ToolCalls } from "./tool-calls";

afterEach(cleanup);

function ai(id: string, calls: [string, Record<string, unknown>][], text = ""): Message {
  return {
    type: "ai",
    id,
    content: text,
    tool_calls: calls.map(([name, args], i) => ({ name, args, id: `${id}-c${i}`, type: "tool_call" })),
  } as AIMessage;
}

function tool(callId: string, content: string, name = "bash"): Message {
  return { type: "tool", id: `r-${callId}`, name, tool_call_id: callId, content } as ToolMessage;
}

function human(id: string): Message {
  return { type: "human", id, content: "hi" } as Message;
}

const wrap = (messages: Message[]) => messages.map((message) => ({ message, trailingArtifacts: [] }));

function shape(messages: Message[]): string[] {
  return segmentActivity(wrap(messages)).map((item) =>
    item.kind === "activity"
      ? `A[${item.entries.map((e) => e.message.id).join(",")}]`
      : `${item.entry.message.id ?? ""}${item.callsInSegment ? "*" : ""}`,
  );
}

describe("segmentActivity", () => {
  it("连续的只有调用的消息与它们的结果并成一段", () => {
    expect(
      shape([
        human("h"),
        ai("a1", [["bash", { commands: "ls" }]]),
        tool("a1-c0", "x"),
        ai("a2", [["read_file", { file_path: "f" }]]),
        tool("a2-c0", "y", "read_file"),
        ai("end", [], "done"),
      ]),
    ).toEqual(["h", "A[a1,r-a1-c0,a2,r-a2-c0]", "end"]);
  });

  it("长正文的消息切段；它自己的调用接着后面的执行过程一起折，顺序不变", () => {
    expect(
      shape([
        ai("a1", [["bash", {}]]),
        tool("a1-c0", "x"),
        ai("a2", [["run_workflow", {}]], "批量提交没成功，改成逐个提交。" + "原因是……".repeat(60)),
        tool("a2-c0", "x", "run_workflow"),
        ai("a3", [["bash", {}]]),
        tool("a3-c0", "x"),
        ai("end", [], "好了"),
        human("h"),
      ]),
    ).toEqual(["a1", "r-a1-c0", "a2*", "A[a2,r-a2-c0,a3,r-a3-c0]", "end", "h"]);
  });

  it("短旁白加调用并入活动段，旁白成为步骤行的说明", () => {
    const msgs = [
      ai("a1", [["bash", {}]], "I'll start by looking at the workspace layout."),
      tool("a1-c0", "x"),
      ai("a2", [["read_file", {}]], "Now reading the config."),
      tool("a2-c0", "y", "read_file"),
      ai("end", [], "done"),
    ];
    expect(shape(msgs)).toEqual(["A[a1,r-a1-c0,a2,r-a2-c0]", "end"]);
    const runs = activityRuns(wrap(msgs).slice(0, 4), {}, []);
    expect(runs.map((r) => r.note)).toEqual(["I'll start by looking at the workspace layout.", "Now reading the config."]);
  });

  it("长正文与带结构化内容的正文不并入", () => {
    const long = "x".repeat(300);
    expect(
      shape([ai("a1", [["bash", {}]], long), tool("a1-c0", "x"), ai("a2", [["bash", {}]]), tool("a2-c0", "x"), ai("end", [], "ok")]),
    ).toEqual(["a1*", "A[a1,r-a1-c0,a2,r-a2-c0]", "end"]);
    expect(
      shape([ai("a1", [["bash", {}]], "# Title\nshort"), tool("a1-c0", "x"), ai("a2", [["bash", {}]]), tool("a2-c0", "x"), ai("end", [], "ok")]),
    ).toEqual(["a1*", "A[a1,r-a1-c0,a2,r-a2-c0]", "end"]);
  });

  it("最终回复（无调用）即使很短也不并入", () => {
    expect(
      shape([ai("a1", [["bash", {}]]), tool("a1-c0", "x"), ai("a2", [["bash", {}]]), tool("a2-c0", "x"), ai("end", [], "Done."), human("h")]),
    ).toEqual(["A[a1,r-a1-c0,a2,r-a2-c0]", "end", "h"]);
  });

  it("带正文那条的调用凑不成段时回到它自己下面", () => {
    expect(
      shape([ai("a1", [["run_workflow", {}]], "先跑一个"), tool("a1-c0", "x", "run_workflow"), ai("end", [], "done")]),
    ).toEqual(["a1", "r-a1-c0", "end"]);
  });

  it("最后一条 AI 消息单独画，重新生成与分支切换挂在它上面（cx 审查 #1）", () => {
    expect(
      shape([
        ai("a0", [["bash", {}]]),
        tool("a0-c0", "x"),
        ai("a1", [["bash", {}]]),
        tool("a1-c0", "x"),
        ai("a2", [["bash", {}]]),
        tool("a2-c0", "x"),
      ]),
    ).toEqual(["A[a0,r-a0-c0,a1,r-a1-c0]", "a2", "r-a2-c0"]);
  });

  it("挂了自定义组件的计划更新消息不丢（cx 审查 #2）", () => {
    const items = segmentActivity(
      wrap([
        ai("p1", [["update_plan", { items: [] }]]),
        tool("p1-c0", "ok", "update_plan"),
        ai("end", [], "done"),
      ]),
      { excludeCustomUi: new Set(["p1"]) },
    );
    expect(items.map((i) => (i.kind === "message" ? i.entry.message.id : "A"))).toEqual(["p1", "end"]);
  });

  it("人类消息切段", () => {
    expect(
      shape([ai("a1", [["bash", {}]]), tool("a1-c0", "x"), human("h"), ai("a2", [["bash", {}]]), tool("a2-c0", "x"), ai("end", [], "ok")]),
    ).toEqual(["a1", "r-a1-c0", "h", "a2", "r-a2-c0", "end"]);
  });

  it("只有一次调用的段不包装；最后一条消息永远不进段", () => {
    expect(shape([ai("a1", [["bash", {}]]), tool("a1-c0", "x"), ai("a2", [["bash", {}]])])).toEqual([
      "a1",
      "r-a1-c0",
      "a2",
    ]);
  });

  it("产物结果切段，它自己单独渲染成卡片", () => {
    const artifact = JSON.stringify({ ok: true, kind: "artifact", data: { artifact_id: "x", title: "R" } });
    expect(
      shape([
        ai("a1", [["bash", {}]]),
        tool("a1-c0", "x"),
        ai("a2", [["create_artifact", {}]]),
        tool("a2-c0", artifact, "create_artifact"),
        ai("a3", [["bash", {}]]),
        tool("a3-c0", "x"),
        ai("end", [], "done"),
      ]),
    ).toEqual(["A[a1,r-a1-c0,a2]", "r-a2-c0", "a3", "r-a3-c0", "end"]);
  });
});

function thinking(id: string, calls: [string, Record<string, unknown>][], reasoning: string): Message {
  const m = ai(id, calls) as AIMessage;
  return { ...m, additional_kwargs: { reasoning_content: reasoning } } as AIMessage;
}

describe("推理不切段", () => {
  it("只有调用与推理的消息照样并进活动段（推理模型每条调用都带推理）", () => {
    expect(
      shape([
        human("h"),
        thinking("a1", [["bash", { commands: "ls" }]], "先看目录"),
        tool("a1-c0", "x"),
        thinking("a2", [["read_file", { file_path: "f" }]], "再读文件"),
        tool("a2-c0", "y", "read_file"),
        ai("end", [], "done"),
      ]),
    ).toEqual(["h", "A[a1,r-a1-c0,a2,r-a2-c0]", "end"]);
  });

  it("段展开后按顺序显示各条的推理，收起时不显示", async () => {
    const entries = wrap([
      thinking("a1", [["bash", { commands: "ls" }]], "先看目录"),
      thinking("a2", [["bash", { commands: "pwd" }]], "再确认位置"),
    ]);
    const reasoning = activityReasoning(entries);
    expect(reasoning).toBe("先看目录\n\n再确认位置");
    render(<ActivitySegment runs={activityRuns(entries, {}, [])} reasoning={reasoning} />);
    const seg = screen.getByTestId("activity-segment");
    expect(within(seg).queryByText("思考过程")).toBeNull();
    await userEvent.click(within(seg).getAllByRole("button")[0]);
    await userEvent.click(within(seg).getByText("思考过程"));
    expect(within(seg).getByText("先看目录")).toBeInTheDocument();
    expect(within(seg).getByText("再确认位置")).toBeInTheDocument();
  });
});

describe("ActivitySegment", () => {
  const entries = wrap([
    ai("a1", [["bash", { commands: "ls" }]]),
    ai("a2", [["bash", { commands: "false" }]]),
    ai("a3", [["edit_workflow", {}]]),
  ]);
  const results = {
    "a1-c0": tool("a1-c0", "a\n[Command succeeded with exit code 0]") as ToolMessage,
    "a2-c0": tool("a2-c0", "[Command failed with exit code 1]") as ToolMessage,
    "a3-c0": tool("a3-c0", "ok", "edit_workflow") as ToolMessage,
  };

  it("收起时一行按动作类别计数；失败也折起来，段头不显示失败数", () => {
    render(<ActivitySegment runs={activityRuns(entries, results, [])} />);
    const seg = screen.getByTestId("activity-segment");
    expect(seg).toHaveTextContent("运行命令 2 次 · 编辑流程 1 次");
    expect(seg).not.toHaveTextContent("失败");
    expect(within(seg).queryByText("false")).toBeNull();
    expect(within(seg).queryByText("ls")).toBeNull();
  });

  it("收起时仍露出进行中与待批准的调用", () => {
    const pending = wrap([
      ai("b1", [["bash", { commands: "ls" }]]),
      ai("b2", [["bash", { commands: "sleep 9" }]]),
      ai("b3", [["file_delete", { path: "x" }]]),
    ]);
    const done = { "b1-c0": tool("b1-c0", "a\n[Command succeeded with exit code 0]") as ToolMessage };
    render(<ActivitySegment runs={activityRuns(pending, done, ["file_delete"])} />);
    const seg = screen.getByTestId("activity-segment");
    expect(within(seg).getByText("sleep 9")).toBeInTheDocument();
    expect(within(seg).getByText("待批准")).toBeInTheDocument();
    expect(within(seg).queryByText("ls")).toBeNull();
  });

  it("收起时是占满列宽的无框一行（与单个工具调用行一致）、无彩色竖条；段以失败收尾时才整体标红", () => {
    const { rerender } = render(<ActivitySegment runs={activityRuns(entries, results, [])} />);
    let seg = screen.getByTestId("activity-segment");
    expect(seg.className).toContain("w-full");
    expect(seg.className).not.toMatch(/\bborder\b/);
    expect(seg.className).not.toContain("rounded-full");
    expect(seg.className).not.toMatch(/border-l-|bg-brand/);
    expect(seg.dataset.state).toBe("done"); // 中途失败被绕过，不标红
    const endsBad = wrap([
      ai("c1", [["bash", { commands: "ls" }]]),
      ai("c2", [["bash", { commands: "false" }]]),
    ]);
    const res = {
      "c1-c0": tool("c1-c0", "a\n[Command succeeded with exit code 0]") as ToolMessage,
      "c2-c0": tool("c2-c0", "[Command failed with exit code 1]") as ToolMessage,
    };
    rerender(<ActivitySegment runs={activityRuns(endsBad, res, [])} />);
    seg = screen.getByTestId("activity-segment");
    expect(seg.dataset.state).toBe("failed");
    expect(within(seg).getByText(/运行命令 2 次/).className).toContain("text-destructive");
  });

  it("点开段头列出全部调用", async () => {
    render(<ActivitySegment runs={activityRuns(entries, results, [])} />);
    // 段头的可访问名称就是可见的摘要（cx 审查 #5），不是一句泛泛的「展开」。
    await userEvent.click(screen.getByRole("button", { name: /运行命令 2 次 · 编辑流程 1 次/ }));
    expect(screen.getByText("ls")).toBeInTheDocument();
    expect(screen.getByText("false")).toBeInTheDocument();
  });
});

describe("命令结果", () => {
  it("尾注从末尾往前摘：退出码、规则说明", () => {
    const parsed = parseShellOutput(
      "line1\nline2\n\n[Command failed with exit code 2]\n[Permission rules: rm x → rm(ask)]",
    );
    expect(parsed).toMatchObject({
      output: "line1\nline2",
      exitCode: 2,
      notes: ["rm x → rm(ask)"],
      failed: true,
    });
  });

  it("规则说明里的命令跨多行时，退出码照样认得出（cx 审查 #3）", () => {
    const parsed = parseShellOutput(
      "Traceback\n[Command failed with exit code 1]\n[Permission rules: python -c 'import x\nx.run()' → python(ask)]",
    );
    expect(parsed.exitCode).toBe(1);
    expect(parsed.failed).toBe(true);
    expect(parsed.output).toBe("Traceback");
    expect(parsed.notes).toEqual(["python -c 'import x\nx.run()' → python(ask)"]);
  });

  it("命令自己打印的「被掐断」字样是输出，不是失败（cx 审查 #4）", () => {
    const parsed = parseShellOutput("[Command terminated after exceeding a limit]\n[Command succeeded with exit code 0]");
    expect(parsed).toMatchObject({ exitCode: 0, stopped: null, failed: false });
    expect(parsed.output).toBe("[Command terminated after exceeding a limit]");
  });

  it("超限掐断、限额结束都算失败", () => {
    expect(parseShellOutput("x\n[Command terminated after exceeding the 10-byte output limit — redirect it]").failed).toBe(true);
    const ended = parseShellOutput("x\n[Command succeeded with exit code 0]\n[Command ended by the memory limit]");
    expect(ended).toMatchObject({ exitCode: 0, stopped: "Command ended by the memory limit", failed: true });
  });

  it("正文里的同形行不当尾注", () => {
    const parsed = parseShellOutput("[Command failed with exit code 1]\nreal output\n[Command succeeded with exit code 0]");
    expect(parsed.exitCode).toBe(0);
    expect(parsed.output).toBe("[Command failed with exit code 1]\nreal output");
    expect(parsed.failed).toBe(false);
  });

  it("非 0 退出码与被掐断都算失败——此前显示成绿色对勾", () => {
    const msg = (content: string) => ({ type: "tool", content, tool_call_id: "c" }) as ToolMessage;
    expect(deriveToolStatus(msg("oops\n[Command failed with exit code 1]"), false)).toBe("error");
    expect(deriveToolStatus(msg("x\n[Command terminated after exceeding the 1-byte output limit — redirect]"), false)).toBe(
      "error",
    );
    expect(deriveToolStatus(msg("fine\n[Command succeeded with exit code 0]"), false)).toBe("success");
  });

  it("展开是「$ 命令」+ 输出 + 退出码；长输出只露首尾", async () => {
    const out = Array.from({ length: 30 }, (_, i) => `row${i}`).join("\n");
    render(
      <ToolCalls
        toolCalls={[{ name: "bash", args: { commands: "seq 30", timeout_s: 120 }, id: "c1", type: "tool_call" }]}
        results={{ c1: tool("c1", `${out}\n[Command succeeded with exit code 0]`) as ToolMessage }}
      />,
    );
    await userEvent.click(screen.getByRole("button", { name: "展开详情" }));
    expect(screen.getByText("row0", { exact: false })).toBeInTheDocument();
    expect(screen.queryByText("row15", { exact: false })).toBeNull();
    expect(screen.getByText("退出码 0")).toBeInTheDocument();
    expect(screen.getByText("timeout_s=120")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /展开其余 20 行/ }));
    expect(screen.getByText("row15", { exact: false })).toBeInTheDocument();
  });
});

describe("计划更新不进消息流", () => {
  it("只有计划更新的消息与其结果被拿掉，也不计入段头", () => {
    expect(
      shape([
        ai("a1", [["bash", {}]]),
        tool("a1-c0", "x"),
        ai("p1", [["update_plan", { items: [] }]]),
        tool("p1-c0", "ok", "update_plan"),
        ai("a2", [["bash", {}]]),
        tool("a2-c0", "x"),
        ai("end", [], "done"),
      ]),
    ).toEqual(["A[a1,r-a1-c0,a2,r-a2-c0]", "end"]);
    const runs = activityRuns(wrap([ai("m", [["bash", {}], ["update_plan", {}]])]), {}, []);
    expect(runs.map((r) => r.call.name)).toEqual(["bash"]);
  });

  it("单独渲染时也不出现「更新计划」一行", () => {
    const { container } = render(
      <ToolCalls toolCalls={[{ name: "update_plan", args: { items: [] }, id: "p1", type: "tool_call" }]} />,
    );
    expect(container).toBeEmptyDOMElement();
  });
});

describe("行内摘要", () => {
  it("运行流程说提交了哪些文件，选定工具说选了谁", () => {
    render(
      <ToolCalls
        toolCalls={[
          {
            name: "run_workflow",
            args: { action: "start", scope: "single", step_id: "fd_1", datasets: ["/d/raw/A_100ng.mzML", "/d/raw/B.mzML", "/d/raw/C.mzML"] },
            id: "w1",
            type: "tool_call",
          },
          { name: "run_workflow", args: { action: "cancel" }, id: "w2", type: "tool_call" },
          { name: "find_tools", args: { op: "choose", decision: "reuse", tool: "flashdeconv" }, id: "f1", type: "tool_call" },
        ]}
      />,
    );
    expect(screen.getByText("A_100ng.mzML 等 2 个文件")).toBeInTheDocument();
    expect(screen.getByText("停止运行")).toBeInTheDocument();
    expect(screen.getByText("选用 flashdeconv")).toBeInTheDocument();
    expect(screen.queryByText(/fd_1|single/)).toBeNull();
  });
});
