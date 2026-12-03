import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ComponentProps } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LangProvider, useLang } from "@/i18n";
import { attentionDictionaries } from "@/i18n/attention";
import type { FocusAttention, FocusEntry } from "@/lib/thread-activity";

import { AttentionCard } from "./AttentionCard";
import { Composer } from "./Composer";

const activityMock = vi.hoisted(() => ({
  focus: null as FocusEntry | null,
}));

vi.mock("@/providers/ThreadActivity", () => ({
  useThreadActivity: () => ({
    rowStateOf: () => "idle",
    unreadOf: () => false,
    notify: { system: false, showTitle: true },
    setNotify: async () => {},
    focus: activityMock.focus,
    jobsSignal: 0,
    goalSignal: 0,
    refreshFocus: async () => {},
  }),
}));

vi.mock("@/lib/engine-ready", () => ({ useEngineReady: () => ({ engine: "ready", viewerReady: true }) }));
vi.mock("@/providers/Stream", () => ({ useStreamContext: () => ({ isLoading: false, setApprovalMode: vi.fn() }) }));
vi.mock("./useThreadGoal", () => ({ useThreadGoal: () => ({ goal: null, available: true, refresh: vi.fn(), setState: vi.fn() }) }));
vi.mock("./GoalBar", () => ({ GoalBar: () => <div data-testid="goal-bar-stub" /> }));
vi.mock("./PlanTray", () => ({ PlanTray: () => null }));
vi.mock("./ModelPicker", () => ({ ModelPicker: () => null }));
vi.mock("./TokenMeter", () => ({ TokenMeter: () => null }));
vi.mock("../workspace-badge", () => ({ WorkspaceBadge: () => null }));
vi.mock("../ContentBlocksPreview", () => ({ ContentBlocksPreview: () => null }));
vi.mock("../ms-file-preview", () => ({ MsFilePreview: () => null }));
vi.mock("../messages/approval/approval-form", () => ({ ApprovalForm: () => null }));
vi.mock("../ms-file-upload", () => ({ abortMsUpload: vi.fn(), MsFilePicker: () => null }));

function makeFocus(
  attention: FocusAttention | null,
  overrides: Partial<FocusEntry> = {},
): FocusEntry {
  return {
    thread_id: "t1",
    state: "running",
    request_id: "req-1",
    segment: null,
    active_run: null,
    jobs: [],
    wake: { pending: false },
    goal: null,
    attention,
    ...overrides,
  };
}

function LangSwitcher({ target }: { target: "zh" | "en" }) {
  const { setLang } = useLang();
  return (
    <button type="button" data-testid="switch-lang" onClick={() => setLang(target)}>
      switch
    </button>
  );
}

function renderCard(props: { threadId?: string | null; onStop?: () => void; lang?: "zh" | "en" } = {}) {
  const onStop = props.onStop ?? vi.fn();
  const threadId = props.threadId === undefined ? "t1" : props.threadId;
  const view = render(
    <LangProvider>
      <LangSwitcher target={props.lang ?? "en"} />
      <AttentionCard threadId={threadId} onStop={onStop} />
    </LangProvider>,
  );
  if (props.lang === "en") {
    fireEvent.click(screen.getByTestId("switch-lang"));
  }
  return { ...view, onStop };
}

beforeEach(() => {
  activityMock.focus = null;
  window.localStorage.clear();
});

afterEach(() => {
  cleanup();
  window.localStorage.clear();
  vi.restoreAllMocks();
});

describe("attention i18n dictionary", () => {
  it("keeps zh and en keys aligned without empty values", () => {
    const { zh, en } = attentionDictionaries;
    expect(Object.keys(en).sort()).toEqual(Object.keys(zh).sort());
    for (const v of [...Object.values(zh), ...Object.values(en)]) {
      expect(v.trim()).not.toBe("");
    }
  });
});

describe("AttentionCard", () => {
  it("does not render when focus or attention is null, threadId mismatches, or source is goal", () => {
    const { rerender, onStop } = renderCard();
    expect(screen.queryByTestId("attention-card")).toBeNull();

    activityMock.focus = makeFocus(null);
    rerender(
      <LangProvider>
        <AttentionCard threadId="t1" onStop={onStop} />
      </LangProvider>,
    );
    expect(screen.queryByTestId("attention-card")).toBeNull();

    const chatAtt: FocusAttention = {
      id: "att-1",
      source: "chat",
      kind: "repeated_call",
      facts: { value: 4, threshold: 4 },
      actions: ["dismiss", "stop"],
    };
    activityMock.focus = makeFocus(chatAtt, { thread_id: "t-other" });
    rerender(
      <LangProvider>
        <AttentionCard threadId="t1" onStop={onStop} />
      </LangProvider>,
    );
    expect(screen.queryByTestId("attention-card")).toBeNull();

    rerender(
      <LangProvider>
        <AttentionCard threadId={null} onStop={onStop} />
      </LangProvider>,
    );
    expect(screen.queryByTestId("attention-card")).toBeNull();

    activityMock.focus = makeFocus({
      ...chatAtt,
      source: "goal",
      kind: "goal_budget_turns",
    });
    rerender(
      <LangProvider>
        <AttentionCard threadId="t1" onStop={onStop} />
      </LangProvider>,
    );
    expect(screen.queryByTestId("attention-card")).toBeNull();
  });

  const KIND_CASES: Array<{
    kind: string;
    facts: Record<string, unknown>;
    zhMatch: RegExp;
    enMatch: RegExp;
    extraMatch?: RegExp;
  }> = [
    {
      kind: "repeated_call",
      facts: { value: 4, threshold: 4 },
      zhMatch: /4.*4/,
      enMatch: /4.*4/,
    },
    {
      kind: "ping_pong",
      facts: { value: 6, threshold: 6 },
      zhMatch: /6.*6/,
      enMatch: /6.*6/,
    },
    {
      kind: "no_progress",
      facts: { value: 31, threshold: 30 },
      zhMatch: /31.*30/,
      enMatch: /31.*30/,
    },
    {
      kind: "long_segment",
      facts: { value: 125, threshold: 120 },
      zhMatch: /125.*120/,
      enMatch: /125.*120/,
    },
    {
      kind: "wake_idle",
      facts: { value: 3, threshold: 3 },
      zhMatch: /3.*3/,
      enMatch: /3.*3/,
    },
    {
      kind: "token_heavy",
      facts: { value: 35_000_000, threshold: 35_000_000 },
      zhMatch: /35,000,000/,
      enMatch: /35,000,000/,
    },
    {
      kind: "context_pressure",
      facts: { value: 2, threshold: 2 },
      zhMatch: /2.*2/,
      enMatch: /2.*2/,
    },
    {
      kind: "model_unavailable",
      facts: { value: 3, threshold: 3 },
      zhMatch: /3.*3/,
      enMatch: /3.*3/,
    },
    {
      kind: "step_limit",
      facts: { value: "STEP_BUDGET" },
      zhMatch: /步数上限/,
      enMatch: /step limit/i,
    },
    {
      kind: "disk_scratch_over",
      facts: {
        scope: ".msryzen/scratch/t1",
        used_bytes: 21 * 1024 ** 3,
        limit_bytes: 20 * 1024 ** 3,
        value: 21 * 1024 ** 3,
        threshold: 20 * 1024 ** 3,
        top: [{ path: "big.bin", bytes: 512 * 1024 ** 2 }],
        incomplete: true,
      },
      zhMatch: /21\.0 GB.*20\.0 GB/,
      enMatch: /21\.0 GB.*20\.0 GB/,
      extraMatch: /big\.bin/,
    },
    {
      kind: "disk_state_over",
      facts: {
        scope: ".msryzen/state/threads/t1",
        used_bytes: 3 * 1024 ** 3,
        limit_bytes: 2 * 1024 ** 3,
        value: 3 * 1024 ** 3,
        threshold: 2 * 1024 ** 3,
      },
      zhMatch: /3\.0 GB.*2\.0 GB/,
      enMatch: /3\.0 GB.*2\.0 GB/,
    },
    {
      kind: "disk_volume_low",
      facts: {
        scope: "volume",
        free_bytes: 5 * 1024 ** 3,
        total_bytes: 100 * 1024 ** 3,
        used_bytes: 95 * 1024 ** 3,
        limit_bytes: 20 * 1024 ** 3,
        value: 5 * 1024 ** 3,
        threshold: 20 * 1024 ** 3,
      },
      zhMatch: /5\.0 GB.*100 GB.*20\.0 GB/,
      enMatch: /5\.0 GB.*100 GB.*20\.0 GB/,
    },
    {
      kind: "future_unseen_kind",
      facts: { value: 9 },
      zhMatch: /运行提醒/,
      enMatch: /attention notice/i,
    },
  ];

  it.each(KIND_CASES)(
    "renders $kind cleanly in zh and en without exposing raw identifiers",
    ({ kind, facts, zhMatch, enMatch, extraMatch }) => {
      activityMock.focus = makeFocus({
        id: `att-${kind}`,
        source: "chat",
        kind,
        facts,
        actions: ["dismiss", "stop"],
      });

      const { unmount } = renderCard();
      const cardZh = screen.getByTestId("attention-card");
      expect(cardZh.textContent).toMatch(zhMatch);
      expect(cardZh.textContent).not.toContain("STEP_BUDGET");
      expect(cardZh.textContent).not.toContain(kind);
      if (extraMatch) expect(cardZh.textContent).toMatch(extraMatch);
      expect(screen.getByRole("button", { name: "知道了" })).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "停止" })).toBeInTheDocument();
      unmount();

      renderCard({ lang: "en" });
      const cardEn = screen.getByTestId("attention-card");
      expect(cardEn.textContent).toMatch(enMatch);
      expect(cardEn.textContent).not.toContain("STEP_BUDGET");
      expect(cardEn.textContent).not.toContain(kind);
      if (extraMatch) expect(cardEn.textContent).toMatch(extraMatch);
      expect(screen.getByRole("button", { name: "Dismiss" })).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Stop" })).toBeInTheDocument();
    },
  );

  it("persists dismiss state locally by id, reappears on new id, and forwards stop", async () => {
    const onStop = vi.fn();
    const att1: FocusAttention = {
      id: "att-1",
      source: "chat",
      kind: "repeated_call",
      facts: { value: 4, threshold: 4 },
      actions: ["dismiss", "stop"],
    };
    activityMock.focus = makeFocus(att1);

    const view = renderCard({ onStop });
    await userEvent.click(screen.getByRole("button", { name: "停止" }));
    expect(onStop).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("attention-card")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "知道了" }));
    expect(screen.queryByTestId("attention-card")).toBeNull();
    view.unmount();

    renderCard({ onStop });
    expect(screen.queryByTestId("attention-card")).toBeNull();

    activityMock.focus = makeFocus({
      ...att1,
      id: "att-2",
      facts: { value: 8, threshold: 4 },
    });
    const view2 = renderCard({ onStop });
    expect(screen.getByTestId("attention-card")).toHaveAttribute("data-attention-id", "att-2");
    view2.unmount();
  });

  it("scopes dismissed ids by threadId so a shared attention id still renders on another thread", async () => {
    const shared: FocusAttention = {
      id: "att-shared",
      source: "chat",
      kind: "repeated_call",
      facts: { value: 4, threshold: 4 },
      actions: ["dismiss", "stop"],
    };
    activityMock.focus = makeFocus(shared, { thread_id: "t-a" });
    const view = renderCard({ threadId: "t-a" });
    await userEvent.click(screen.getByRole("button", { name: "知道了" }));
    expect(screen.queryByTestId("attention-card")).toBeNull();
    expect(JSON.parse(window.localStorage.getItem("msryzen.attention.dismissed.v1") ?? "[]")).toEqual([
      "t-a:att-shared",
    ]);

    activityMock.focus = makeFocus(shared, { thread_id: "t-b" });
    view.rerender(
      <LangProvider>
        <AttentionCard threadId="t-b" onStop={view.onStop} />
      </LangProvider>,
    );
    expect(screen.getByTestId("attention-card")).toHaveAttribute("data-attention-id", "att-shared");
    view.unmount();

    renderCard({ threadId: "t-b" });
    expect(screen.getByTestId("attention-card")).toHaveAttribute("data-attention-id", "att-shared");
  });

  it("renders and dismisses cleanly when localStorage throws or contains corrupt data", async () => {
    activityMock.focus = makeFocus({
      id: "att-ls-err",
      source: "chat",
      kind: "no_progress",
      facts: { value: 35, threshold: 30 },
      actions: ["dismiss", "stop"],
    });

    const getSpy = vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new DOMException("blocked", "SecurityError");
    });
    const setSpy = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("quota", "QuotaExceededError");
    });

    renderCard();
    expect(screen.getByTestId("attention-card")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "知道了" }));
    expect(screen.queryByTestId("attention-card")).toBeNull();
    expect(getSpy).toHaveBeenCalled();
    expect(setSpy).toHaveBeenCalled();

    cleanup();
    vi.restoreAllMocks();
    window.localStorage.setItem("msryzen.attention.dismissed.v1", "{corrupt-json");
    renderCard();
    expect(screen.getByTestId("attention-card")).toBeInTheDocument();
  });

  it("mounts inside Composer alongside GoalBar and forwards stop to handleCancel", async () => {
    const handleCancel = vi.fn();
    activityMock.focus = makeFocus({
      id: "att-composer",
      source: "chat",
      kind: "repeated_call",
      facts: { value: 4, threshold: 4 },
      actions: ["dismiss", "stop"],
    });

    const composerProps: ComponentProps<typeof Composer> = {
      threadId: "t1",
      threadConfig: {
        config: { thread_id: "t1", workspace: "/ws/x", data_roots: [] },
        loading: false,
        error: null,
        isReady: true,
        setWorkspace: vi.fn(),
        addDataRoot: vi.fn(),
        createDemoWorkspace: vi.fn(async () => {}),
        refresh: vi.fn(),
      },
      chatStarted: true,
      input: "",
      citedFiles: [],
      removeCited: vi.fn(),
      setInput: vi.fn(),
      skillPicker: {
        menu: null,
        textareaRef: { current: null },
        onCaretChange: vi.fn(),
        handleKeyDown: () => false,
      } as unknown as ComponentProps<typeof Composer>["skillPicker"],
      contentBlocks: [],
      removeBlock: vi.fn(),
      dropRef: { current: null },
      dragOver: false,
      handlePaste: vi.fn(),
      msFiles: [],
      setMsFiles: vi.fn(),
      hiddenContext: null,
      setHiddenContext: vi.fn(),
      approvalInterrupt: null,
      isInteractiveMode: false,
      dock: {
        open: false,
        activeId: "workbench",
        toggleTab: vi.fn(),
      } as unknown as ComponentProps<typeof Composer>["dock"],
      runningBadgeCount: 0,
      handleSubmit: vi.fn(() => "sent"),
      handleCancel,
    };

    render(
      <LangProvider>
        <Composer {...composerProps} />
      </LangProvider>,
    );

    const card = screen.getByTestId("attention-card");
    const goalBar = screen.getByTestId("goal-bar-stub");
    expect(card.parentElement).toBe(goalBar.parentElement);
    await userEvent.click(screen.getByRole("button", { name: "停止" }));
    expect(handleCancel).toHaveBeenCalledTimes(1);
  });
});
