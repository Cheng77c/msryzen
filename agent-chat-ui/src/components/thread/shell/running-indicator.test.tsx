import { cleanup, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react";
import type { Message } from "@langchain/langgraph-sdk";
import { afterEach, describe, expect, it, vi } from "vitest";

const activityMock = vi.hoisted(() => ({
  focus: null as {
    thread_id: string;
    state: "running" | "waiting_background" | "waiting_approval" | "ended";
    segment: null;
    active_run: null;
    jobs: Array<{ id: string; kind: "workflow" | "conversion" | "autosearch"; state: string }>;
    wake: { pending: boolean };
  } | null,
  runState: {
    state: "ended" as "running" | "waiting_background" | "waiting_approval" | "ended",
    exit: "normal" as "normal" | "cancelled" | "error",
    exitCode: null as string | null,
    jobs: [] as Array<{ id: string; kind: "workflow" | "conversion" | "autosearch"; state: string }>,
    wakePending: false,
  },
}));

const streamMock = vi.hoisted(() => ({
  isLoading: false,
  messages: [] as Message[],
  values: {
    messages: [] as Message[],
    ui: [],
  } as Record<string, unknown> | undefined,
  interrupt: undefined as unknown,
  jobNodeStates: new Map<
    string,
    { node_id?: string; status?: string; job_group_id?: string | null; root_id?: string | null }
  >(),
  getMessagesMetadata: () => undefined,
  setBranch: () => {},
  submit: vi.fn(),
  stop: vi.fn(),
  refreshHistory: vi.fn(async () => {}),
  registerExternalNodes: vi.fn(),
}));

vi.mock("@/providers/ThreadActivity", () => ({
  useThreadActivity: () => ({ focus: activityMock.focus, jobsSignal: 0, goalSignal: 0 }),
  useThreadRunState: () => activityMock.runState,
}));
vi.mock("@/providers/Stream", async () => {
  const actual = await vi.importActual<typeof import("@/providers/Stream")>("@/providers/Stream");
  return {
    ...actual,
    useStreamContext: () => streamMock,
  };
});
vi.mock("@/hooks/useTreePoller", () => ({ useTreePoller: () => ({ trees: [] }) }));
vi.mock("@/providers/Thread", () => ({ useThreads: () => ({ surfaceThread: vi.fn() }) }));
vi.mock("sonner", () => ({ toast: { error: vi.fn() } }));
vi.mock("nuqs", () => ({
  useQueryState: () => [false, () => {}],
  parseAsBoolean: { withDefault: () => ({}) },
}));
vi.mock("use-stick-to-bottom", () => ({
  StickToBottom: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  useStickToBottomContext: () => ({ scrollRef: vi.fn(), contentRef: vi.fn(), isAtBottom: true, stopScroll: vi.fn() }),
}));
vi.mock("@/hooks/use-file-upload", () => ({
  useFileUpload: () => ({
    contentBlocks: [],
    setContentBlocks: vi.fn(),
    dropRef: { current: null },
    removeBlock: vi.fn(),
    dragOver: false,
    handlePaste: vi.fn(),
  }),
}));
vi.mock("@/hooks/use-skill-picker", () => ({ useSkillPicker: () => ({}) }));
vi.mock("@/lib/session-title", () => ({ useTitleOverrideVersion: vi.fn(), getTitleOverride: vi.fn() }));
vi.mock("../chat/useDefaultProject", () => ({ useDefaultProject: vi.fn() }));
vi.mock("./useMessageWindow", () => ({ useMessageWindow: () => ({ items: streamMock.messages }) }));
vi.mock("./HistoryTop", () => ({ HistoryTop: () => null }));
vi.mock("../chat/DemoQueueNotice", () => ({ DemoQueueNotice: () => null }));
vi.mock("../chat/DemoPresets", () => ({ DemoPresets: () => null }));
vi.mock("../chat/ProjectPicker", () => ({ ProjectPicker: () => null }));
vi.mock("../chat/ThreadMenu", () => ({ ThreadMenu: () => null }));
vi.mock("../chat/ViewerHubButton", () => ({ ViewerHubButton: () => null }));
vi.mock("../../settings/SettingsSheet", () => ({ SettingsButton: () => null }));
vi.mock("../agent-inbox", () => ({ ThreadView: () => null }));

import { ArtifactProvider } from "@/components/thread/artifact";
import { LangProvider } from "@/i18n";
import { countRunningJobs } from "@/lib/thread-activity";
import { ChatColumn } from "../chat/ChatColumn";
import { useDockAutoFocus } from "./useDockAutoFocus";

const humanMsg = (id: string, content: string): Message =>
  ({ type: "human", id, content }) as Message;

function setFocusJobs(
  threadId: string,
  jobs: Array<{ id: string; kind: "workflow" | "conversion" | "autosearch"; state: string }>,
) {
  activityMock.focus = {
    thread_id: threadId,
    state: jobs.some((j) => j.state === "QUEUED" || j.state === "RUNNING") ? "waiting_background" : "ended",
    segment: null,
    active_run: null,
    jobs,
    wake: { pending: false },
  };
  activityMock.runState = {
    state: activityMock.focus.state,
    exit: "normal",
    exitCode: null,
    jobs,
    wakePending: false,
  };
}

function ChatWithHook({
  threadId = "t-hdr",
  dockOpenTab = vi.fn(),
}: {
  threadId?: string | null;
  dockOpenTab?: ReturnType<typeof vi.fn>;
}) {
  const runningCount = countRunningJobs(activityMock.runState.jobs);
  return (
    <LangProvider>
      <ArtifactProvider>
        <ChatColumn
          {...({
            threadId,
            threadConfig: { config: { workspace: "/tmp/ws" }, isReady: true, setWorkspace: vi.fn() },
            chatHistoryOpen: true,
            setChatHistoryOpen: vi.fn(),
            onNewChat: vi.fn(),
            onDemoStarted: vi.fn(),
            input: "",
            setInput: vi.fn(),
            citedFiles: [],
            setCitedFiles: vi.fn(),
            artifactContext: {},
            dock: { open: false, activeId: "workbench", openTab: dockOpenTab },
            runningBadgeCount: runningCount,
            hasUserSubmittedRef: { current: false },
          } as any)}
        />
      </ArtifactProvider>
    </LangProvider>
  );
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  window.localStorage.clear();
  streamMock.isLoading = false;
  streamMock.messages = [];
  streamMock.values = { messages: [], ui: [] };
  streamMock.jobNodeStates = new Map();
  activityMock.focus = null;
  activityMock.runState = { state: "ended", exit: "normal", exitCode: null, jobs: [], wakePending: false };
});

describe("header running-tag & useDockAutoFocus from focus.jobs", () => {
  it("counts QUEUED and RUNNING focus.jobs and opens research vs workbench appropriately", async () => {
    window.localStorage.setItem("td.lang", "zh");
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(JSON.stringify({ presets: [], models: [] }), {
          status: 200,
          headers: { "content-type": "application/json" },
        }),
      ),
    );

    const openTab = vi.fn();
    setFocusJobs("t-hdr", [
      { id: "s-1", kind: "autosearch", state: "RUNNING" },
      { id: "s-2", kind: "autosearch", state: "QUEUED" },
      { id: "s-paused", kind: "autosearch", state: "PAUSED" },
    ]);
    render(<ChatWithHook dockOpenTab={openTab} />);

    const sweepTag = await screen.findByTestId("running-tag");
    expect(sweepTag).toHaveTextContent("2 项任务运行中");
    fireEvent.click(sweepTag);
    expect(openTab).toHaveBeenCalledWith("jobs");

    cleanup();
    openTab.mockClear();
    window.localStorage.setItem("td.lang", "en");
    setFocusJobs("t-hdr", [
      { id: "wf-1", kind: "workflow", state: "QUEUED" },
      { id: "conv-1", kind: "conversion", state: "RUNNING" },
      { id: "s-1", kind: "autosearch", state: "RUNNING" },
      { id: "done-1", kind: "workflow", state: "COMPLETED" },
    ]);
    const { rerender } = render(<ChatWithHook dockOpenTab={openTab} />);

    const mixedTag = await screen.findByTestId("running-tag");
    expect(mixedTag).toHaveTextContent("3 tasks running");
    fireEvent.click(mixedTag);
    expect(openTab).toHaveBeenCalledWith("jobs");

    setFocusJobs("t-hdr", [{ id: "wf-1", kind: "workflow", state: "COMPLETED" }]);
    rerender(<ChatWithHook dockOpenTab={openTab} />);
    await waitFor(() => expect(screen.queryByTestId("running-tag")).not.toBeInTheDocument());
  });

  it("excludes PAUSED and AWAITING_APPROVAL autosearch sweeps and baselines initial runs in useDockAutoFocus", async () => {
    setFocusJobs("t-sweep", [
      { id: "r-paused", kind: "autosearch", state: "PAUSED" },
      { id: "r-approval", kind: "autosearch", state: "AWAITING_APPROVAL" },
      { id: "r-init", kind: "autosearch", state: "RUNNING" },
    ]);

    const dock = { open: false, activeId: "workbench", userSwitched: false, openTab: vi.fn() } as any;
    const hasUserSubmittedRef = { current: true };
    const { result, rerender } = renderHook(
      ({ jobsKey }: { jobsKey: string }) =>
        useDockAutoFocus({
          threadId: "t-sweep",
          trees: [],
          messages: [humanMsg("u1", "Check autosearch " + jobsKey)],
          hasUserSubmittedRef,
          dock,
          isLoading: false,
          historyLoading: false,
        }),
      { initialProps: { jobsKey: "init" } },
    );

    expect(result.current.runningSweepCount).toBe(1);
    expect(dock.openTab).not.toHaveBeenCalled();

    setFocusJobs("t-sweep", [
      { id: "r-init", kind: "autosearch", state: "RUNNING" },
      { id: "r-new", kind: "autosearch", state: "RUNNING" },
    ]);
    rerender({ jobsKey: "new" });

    await waitFor(() => expect(result.current.runningSweepCount).toBe(2));
    expect(dock.openTab).toHaveBeenCalledWith("research", { run: "r-new" });
  });
});
