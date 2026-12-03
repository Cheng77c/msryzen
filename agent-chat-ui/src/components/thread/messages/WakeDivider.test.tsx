import { cleanup, render, screen } from "@testing-library/react";
import type { AIMessage, Message, Thread, ToolMessage } from "@langchain/langgraph-sdk";
import { afterEach, describe, expect, it, vi } from "vitest";

const streamMock = vi.hoisted(() => ({
  isLoading: false,
  messages: [] as Message[],
  values: {
    messages: [] as Message[],
    ui: [] as unknown[],
    active_job_refs: [] as Array<Record<string, unknown>>,
  } as Record<string, unknown>,
  interrupt: undefined as unknown,
  jobNodeStates: new Map<string, { node_id?: string; status?: string; job_group_id?: string | null; root_id?: string | null }>(),
  getMessagesMetadata: () => undefined,
  setBranch: () => {},
  submit: vi.fn(),
  stop: vi.fn(),
  refreshHistory: vi.fn(async () => {}),
}));

vi.mock("@/providers/Stream", async () => {
  const actual = await vi.importActual<typeof import("@/providers/Stream")>("@/providers/Stream");
  return {
    ...actual,
    useStreamContext: () => streamMock,
  };
});
vi.mock("nuqs", () => ({
  useQueryState: () => [false, () => {}],
  parseAsBoolean: { withDefault: () => ({}) },
}));
vi.mock("../agent-inbox", () => ({ ThreadView: () => null }));

import { ArtifactProvider } from "@/components/thread/artifact";
import { LangProvider, LANG_STORAGE_KEY } from "@/i18n";
import { extractActiveConversions } from "@/lib/background-tasks";
import { MessageList } from "../chat/MessageList";
import { displayThreadTitle, threadFirstText } from "../history/projects";
import { WakeDivider, wakeNoticeOf } from "./wake-divider";

const sysMsg = (
  id: string,
  systemEvent: Record<string, unknown>,
  content = "[Automatic notice, not written by the user]\n{\"status\":\"COMPLETED\"}",
): Message =>
  ({
    type: "human",
    id,
    content,
    additional_kwargs: { system_event: systemEvent },
  }) as unknown as Message;

const human = (id: string, content: string): Message =>
  ({ type: "human", id, content }) as Message;

const aiCall = (id: string, callId: string, name: string): AIMessage =>
  ({
    type: "ai",
    id,
    content: "",
    tool_calls: [{ id: callId, name, args: {}, type: "tool_call" }],
  }) as unknown as AIMessage;

const toolResult = (id: string, callId: string, name: string, content: string): ToolMessage =>
  ({ type: "tool", id, tool_call_id: callId, name, content }) as unknown as ToolMessage;

function renderMessages(items: Message[], lang: "zh" | "en" = "zh") {
  window.localStorage.setItem(LANG_STORAGE_KEY, lang);
  streamMock.messages = items;
  streamMock.values = { messages: items, ui: [] };
  return render(
    <LangProvider>
      <ArtifactProvider>
        <MessageList items={items} isLoading={false} firstTokenReceived handleRegenerate={() => {}} />
      </ArtifactProvider>
    </LangProvider>,
  );
}

afterEach(() => {
  cleanup();
  window.localStorage.clear();
  streamMock.isLoading = false;
  streamMock.messages = [];
  streamMock.values = { messages: [], ui: [], active_job_refs: [] };
  streamMock.jobNodeStates = new Map();
});

describe("wakeNoticeOf and WakeDivider (system_event only)", () => {
  it("recognizes system_event and ignores legacy wake_notice without system_event", () => {
    const legacy = {
      type: "human",
      id: "do-not-render-run-wake-legacy",
      content: "Legacy body",
      additional_kwargs: {
        wake_notice: { kind: "run_wake", status: "succeeded", name: "TopPIC", count: 1 },
      },
    } as unknown as Message;
    expect(wakeNoticeOf(legacy)).toBeNull();

    const modern = sysMsg("sys-run_wake-1", {
      v: 1,
      kind: "run_wake",
      event: "final",
      job_kind: "workflow",
      job_id: "jg-1",
      status: "completed",
      name: "TopFD -> TopPIC",
      count: 1,
      is_last: true,
    });
    expect(wakeNoticeOf(modern)).toEqual({
      kind: "run_wake",
      jobKind: "workflow",
      status: "succeeded",
      name: "TopFD -> TopPIC",
      count: 1,
    });
  });

  it.each([
    ["completed", "succeeded"],
    ["CONVERTED", "succeeded"],
    ["converted", "succeeded"],
    ["CANCELLED", "cancelled"],
    ["canceled", "cancelled"],
    ["aborted", "cancelled"],
    ["FAILED", "failed"],
    ["failed", "failed"],
    ["SUBMIT_FAILED", "failed"],
  ])("maps status %s case-insensitively to %s", (rawStatus, expectedStatus) => {
    const msg = sysMsg("sys-run_wake-s", {
      v: 1,
      kind: "run_wake",
      event: "final",
      status: rawStatus,
      name: "Run",
      count: 1,
    });
    expect(wakeNoticeOf(msg)?.status).toBe(expectedStatus);
  });

  it("hides progress, samples_confirmed, resumed, and goal_* system events", () => {
    for (const event of ["progress", "samples_confirmed", "resumed"]) {
      const msg = sysMsg(`sys-run_wake-${event}`, {
        v: 1,
        kind: "run_wake",
        event,
        status: "RUNNING",
        name: "Run",
        count: 1,
      });
      expect(wakeNoticeOf(msg)).toBeNull();
    }
    for (const kind of ["goal_continue", "goal_closing"]) {
      const msg = sysMsg(`sys-${kind}-1`, {
        v: 1,
        kind,
        event: kind,
        status: null,
        name: null,
        count: 1,
      });
      expect(wakeNoticeOf(msg)).toBeNull();
    }
  });

  it("renders neutral copy for final wakes without continuation claims in zh and en", () => {
    const single = sysMsg("sys-run_wake-single", {
      v: 1,
      kind: "run_wake",
      event: "final",
      mode: "report",
      is_last: false,
      status: "COMPLETED",
      name: "TopFD -> TopPIC",
      count: 1,
    });
    const batch = sysMsg("sys-run_wake-many", {
      v: 1,
      kind: "run_wake",
      event: "final",
      status: "FAILED",
      name: null,
      count: 3,
    });

    const singleNotice = wakeNoticeOf(single);
    const batchNotice = wakeNoticeOf(batch);
    expect(singleNotice).not.toBeNull();
    expect(batchNotice).not.toBeNull();

    window.localStorage.setItem(LANG_STORAGE_KEY, "zh");
    const zhSingle = render(
      <LangProvider>
        <WakeDivider notice={singleNotice!} />
      </LangProvider>,
    );
    expect(zhSingle.getByTestId("wake-divider")).toHaveTextContent("后台任务已完成：TopFD -> TopPIC（成功）");
    expect(zhSingle.getByTestId("wake-divider").textContent).not.toContain("智能体继续处理结果");

    cleanup();
    const zhBatch = render(
      <LangProvider>
        <WakeDivider notice={batchNotice!} />
      </LangProvider>,
    );
    expect(zhBatch.getByTestId("wake-divider")).toHaveTextContent("3 个后台任务已完成（失败）");
    expect(zhBatch.getByTestId("wake-divider").textContent).not.toContain("智能体继续处理结果");

    cleanup();
    window.localStorage.setItem(LANG_STORAGE_KEY, "en");
    const enSingle = render(
      <LangProvider>
        <WakeDivider notice={singleNotice!} />
      </LangProvider>,
    );
    expect(enSingle.getByTestId("wake-divider")).toHaveTextContent("Background run finished: TopFD -> TopPIC (succeeded)");
    expect(enSingle.getByTestId("wake-divider").textContent).not.toContain("continuing with the results");
  });

  it("renders needs_decision, interrupted, and subagent dividers via system_event", () => {
    const decisionMsg = sysMsg("sys-run_needs_decision-1", {
      v: 1,
      kind: "run_needs_decision",
      event: "needs_decision",
      job_kind: "workflow",
      status: "NEEDS_DECISION",
      name: "TopPIC verify",
      count: 1,
    });
    const interruptedMsg = sysMsg("sys-run_interrupted-1", {
      v: 1,
      kind: "run_interrupted",
      event: "interrupted",
      job_kind: "bash",
      status: "INTERRUPTED",
      name: "Convert script",
      count: 1,
    });
    const subagentMsg = sysMsg("sys-run_wake-sub-1", {
      v: 1,
      kind: "run_wake",
      event: "final",
      job_kind: "subagent",
      status: "COMPLETED",
      name: "flashdeconv",
      count: 1,
    });

    renderMessages([human("u1", "Integrate tool"), decisionMsg, interruptedMsg, subagentMsg], "zh");
    const dividers = screen.getAllByTestId("wake-divider");
    expect(dividers).toHaveLength(3);
    expect(dividers[0]).toHaveAttribute("data-status", "needs_decision");
    expect(dividers[0]).toHaveTextContent("后台任务需要处理：TopPIC verify");
    expect(dividers[1]).toHaveAttribute("data-status", "interrupted");
    expect(dividers[1]).toHaveTextContent("后台任务已中断：Convert script");
    expect(dividers[2]).toHaveAttribute("data-status", "succeeded");
    expect(dividers[2]).toHaveTextContent("工具集成已完成：flashdeconv");

    cleanup();
    renderMessages([human("u1", "Integrate tool"), decisionMsg, interruptedMsg, subagentMsg], "en");
    const enDividers = screen.getAllByTestId("wake-divider");
    expect(enDividers[0]).toHaveTextContent("Background run needs a decision: TopPIC verify");
    expect(enDividers[1]).toHaveTextContent("Background run interrupted: Convert script");
    expect(enDividers[2]).toHaveTextContent("Tool integration finished: flashdeconv");
  });

  it("renders subagentFailed and unnamed needsDecision copy in zh and en", () => {
    const subagentFailed = sysMsg("do-not-render-run-wake-sub-fail", {
      v: 1,
      kind: "run_wake",
      event: "final",
      job_kind: "subagent",
      status: "FAILED",
      name: "flashdeconv",
      count: 1,
    });
    const subagentCancelledUnnamed = sysMsg("do-not-render-run-wake-sub-cancel", {
      v: 1,
      kind: "run_wake",
      event: "final",
      job_kind: "subagent",
      status: "CANCELLED",
      name: null,
      count: 1,
    });
    const unnamedDecision = sysMsg("sys-run_needs_decision-unnamed", {
      v: 1,
      kind: "run_needs_decision",
      event: "needs_decision",
      job_kind: "workflow",
      status: "NEEDS_DECISION",
      name: null,
      count: 1,
    });

    renderMessages(
      [human("u1", "Integrate tool"), subagentFailed, subagentCancelledUnnamed, unnamedDecision],
      "zh",
    );
    const zhDividers = screen.getAllByTestId("wake-divider");
    expect(zhDividers).toHaveLength(3);
    expect(zhDividers[0]).toHaveAttribute("data-status", "failed");
    expect(zhDividers[0]).toHaveTextContent("工具集成已结束：flashdeconv（失败）");
    expect(zhDividers[1]).toHaveAttribute("data-status", "cancelled");
    expect(zhDividers[1]).toHaveTextContent("工具集成已结束（已取消）");
    expect(zhDividers[2]).toHaveAttribute("data-status", "needs_decision");
    expect(zhDividers[2]).toHaveTextContent("后台任务需要处理");

    cleanup();
    renderMessages(
      [human("u1", "Integrate tool"), subagentFailed, subagentCancelledUnnamed, unnamedDecision],
      "en",
    );
    const enDividers = screen.getAllByTestId("wake-divider");
    expect(enDividers[0]).toHaveTextContent("Tool integration ended: flashdeconv (failed)");
    expect(enDividers[1]).toHaveTextContent("Tool integration ended (cancelled)");
    expect(enDividers[2]).toHaveTextContent("Background run needs a decision");
  });

  it("renders subagent result card after wake divider from system_event without reading body", () => {
    const subWake = sysMsg(
      "do-not-render-run-wake-sub-res",
      {
        v: 1,
        kind: "run_wake",
        event: "final",
        job_kind: "subagent",
        status: "COMPLETED",
        name: "toppic",
        count: 1,
        subagent_result: {
          status: "needs_user",
          tool_name: "toppic",
          questions_count: 2,
        },
      },
      "",
    );

    renderMessages([human("u1", "Integrate toppic"), subWake], "zh");
    expect(screen.getByTestId("wake-divider")).toHaveTextContent("工具集成已完成：toppic");
    const card = screen.getByTestId("subagent-result-card");
    expect(card).toHaveAttribute("data-status", "needs_user");
    expect(card).toHaveTextContent("toppic");
    expect(card).toHaveTextContent("2");
  });
});

describe("MessageList system_event filtering (never rendered as user bubble)", () => {
  it("renders a wake divider for backend do-not-render-run-wake- messages carrying system_event final", () => {
    const backendFinalWake = sysMsg(
      "do-not-render-run-wake-jg-42",
      {
        v: 1,
        kind: "run_wake",
        request_id: "req-u1",
        mode: "continue",
        job_id: "jg-42",
        job_kind: "workflow",
        event: "final",
        status: "COMPLETED",
        name: "TopFD -> TopPIC",
        count: 1,
        is_last: true,
      },
      "[Automatic notice, not written by the user]\n{\"status\":\"COMPLETED\"}",
    );

    renderMessages(
      [
        human("u1", "Run workflow"),
        backendFinalWake,
        { type: "ai", id: "a1", content: "Workflow finished." } as Message,
      ],
      "zh",
    );

    expect(screen.getAllByTestId("wake-divider")).toHaveLength(1);
    expect(screen.getByTestId("wake-divider")).toHaveTextContent("后台任务已完成：TopFD -> TopPIC（成功）");
    expect(screen.queryByText(/Automatic notice/)).not.toBeInTheDocument();
  });

  it("renders wake divider without do-not-render prefix and hides non-divider system events", () => {
    const items: Message[] = [
      human("u1", "Run workflow"),
      sysMsg("sys-run_wake-prog", { v: 1, kind: "run_wake", event: "progress", status: "RUNNING", name: "Prog" }, "[Automatic notice] progress payload"),
      sysMsg("sys-run_wake-conf", { v: 1, kind: "run_wake", event: "samples_confirmed", status: "CONFIRMED", name: "m1" }, "[Automatic notice] samples payload"),
      sysMsg("sys-run_wake-res", { v: 1, kind: "run_wake", event: "resumed", status: "RUNNING", name: "Resumed" }, "[Automatic notice] resumed payload"),
      sysMsg("sys-goal_continue-1", { v: 1, kind: "goal_continue", event: "goal_continue" }, "[Automatic notice] goal continue"),
      human("do-not-render-goal-1", "[Automatic notice] legacy goal"),
      {
        type: "human",
        id: "do-not-render-run-wake-old",
        content: "[Automatic notice] legacy wake",
        additional_kwargs: { wake_notice: { kind: "run_wake", status: "succeeded", name: "Old", count: 1 } },
      } as unknown as Message,
      sysMsg("sys-run_wake-final", { v: 1, kind: "run_wake", event: "final", job_kind: "workflow", status: "COMPLETED", name: "Search", count: 1 }, "[Automatic notice] final payload"),
      { type: "ai", id: "a1", content: "Here are the results." } as Message,
    ];

    renderMessages(items, "zh");

    expect(screen.getByText("Run workflow")).toBeInTheDocument();
    expect(screen.getByText("Here are the results.")).toBeInTheDocument();
    expect(screen.getAllByTestId("wake-divider")).toHaveLength(1);
    expect(screen.getByTestId("wake-divider")).toHaveTextContent("后台任务已完成：Search（成功）");

    for (const forbidden of [
      "progress payload",
      "samples payload",
      "resumed payload",
      "goal continue",
      "legacy goal",
      "legacy wake",
      "final payload",
    ]) {
      expect(screen.queryByText(new RegExp(forbidden))).not.toBeInTheDocument();
    }
  });
});

describe("sidebar title and background state helpers use system_event", () => {
  it("excludes system_event messages from threadFirstText and displayThreadTitle", () => {
    const wakeOnlyThread = {
      thread_id: "t-wake-only",
      values: {
        messages: [
          sysMsg("sys-run_wake-1", { v: 1, kind: "run_wake", event: "final", status: "COMPLETED" }, "[Automatic notice] facts"),
        ],
      },
    } as unknown as Thread;
    expect(threadFirstText(wakeOnlyThread)).toBe("");
    expect(displayThreadTitle(wakeOnlyThread, "新对话")).toBe("新对话");

    const wakeThenUserThread = {
      thread_id: "t-wake-first",
      values: {
        messages: [
          sysMsg("sys-run_wake-1", { v: 1, kind: "run_wake", event: "final", status: "COMPLETED" }, "[Automatic notice] facts"),
          human("u1", "Analyze HeLa digest"),
        ],
      },
    } as unknown as Thread;
    expect(threadFirstText(wakeThenUserThread)).toBe("Analyze HeLa digest");
    expect(displayThreadTitle(wakeThenUserThread, "新对话")).toBe("Analyze HeLa digest");
  });

  it("detects conversion wake and stopped turn boundary from system_event without prefix or body JSON", () => {
    const startAi = aiCall("ai1", "c1", "convert_library");
    const startOk = toolResult(
      "t1",
      "c1",
      "convert_library",
      JSON.stringify({ ok: true, kind: "submission", status: "running", task_id: "conversion_99", output_path: "libs/a.tsv" }),
    );
    const wrongKind = sysMsg(
      "sys-run_wake-conversion_99",
      { v: 1, kind: "run_wake", event: "final", job_kind: "workflow", job_id: "conversion_99", status: "converted" },
      "not parsed",
    );
    expect(extractActiveConversions([human("u1", "go"), startAi, startOk, wrongKind])).toHaveLength(1);

    const sysClear = sysMsg(
      "sys-run_wake-n99",
      { v: 1, kind: "run_wake", event: "final", job_kind: "conversion", job_id: "conversion_99", status: "CONVERTED" },
      "plain facts without json",
    );
    expect(extractActiveConversions([human("u1", "go"), startAi, startOk, sysClear])).toEqual([]);
  });
});
