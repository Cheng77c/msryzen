import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { LangProvider } from "@/i18n";
import { ChatColumn } from "./ChatColumn";

vi.mock("use-stick-to-bottom", () => ({
  StickToBottom: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  useStickToBottomContext: () => ({ scrollRef: vi.fn(), contentRef: vi.fn(), isAtBottom: true }),
}));
vi.mock("@/providers/Stream", () => ({ useStreamContext: () => ({ isLoading: false, messages: [], values: {} }) }));
vi.mock("@/hooks/use-file-upload", () => ({ useFileUpload: () => ({ contentBlocks: [], setContentBlocks: vi.fn(), dropRef: { current: null }, removeBlock: vi.fn(), dragOver: false, handlePaste: vi.fn() }) }));
vi.mock("@/hooks/use-skill-picker", () => ({ useSkillPicker: () => ({}) }));
vi.mock("@/lib/session-title", () => ({ useTitleOverrideVersion: vi.fn(), getTitleOverride: vi.fn() }));
vi.mock("./useChatSubmit", () => ({ useChatSubmit: () => ({ firstTokenReceived: false, handleSubmit: vi.fn(), handleCancel: vi.fn(), handleRegenerate: vi.fn() }) }));
vi.mock("./useDefaultProject", () => ({ useDefaultProject: vi.fn() }));
vi.mock("../shell/useMessageWindow", () => ({ useMessageWindow: () => ({ items: [{ type: "human" }] }) }));
vi.mock("../shell/HistoryTop", () => ({ HistoryTop: () => null }));
vi.mock("./MessageList", () => ({ MessageList: ({ readOnly }: { readOnly?: boolean }) => <div data-read-only={String(readOnly)}>History</div> }));
vi.mock("./Composer", () => ({ Composer: ({ demoMode }: { demoMode?: boolean | null }) => <textarea aria-label="conversation input" data-demo-mode={String(demoMode)} /> }));
vi.mock("./DemoQueueNotice", () => ({ DemoQueueNotice: () => null }));
vi.mock("./ThreadMenu", () => ({ ThreadMenu: () => null }));
vi.mock("./ViewerHubButton", () => ({ ViewerHubButton: () => null }));
vi.mock("../../settings/SettingsSheet", () => ({ SettingsButton: () => null }));

function column(threadId: string | null) {
  return <ChatColumn {...({
    threadId, threadConfig: { config: { workspace: "/tmp/workspace" }, isReady: true, setWorkspace: vi.fn() },
    chatHistoryOpen: true, setChatHistoryOpen: vi.fn(), onNewChat: vi.fn(), onDemoStarted: vi.fn(),
    input: "", setInput: vi.fn(), citedFiles: [], setCitedFiles: vi.fn(), artifactContext: {},
    dock: { open: false, activeId: "workbench", openTab: vi.fn() }, runningBadgeCount: 0,
    hasUserSubmittedRef: { current: false },
  } as any)} />;
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

it.each([
  ["zh", "只读示例，不能继续对话"],
  ["en", "Read-only example; conversation cannot be continued"],
])("opens an example without a composer and keeps its history in %s", async (lang, banner) => {
  window.localStorage.setItem("td.lang", lang);
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({
    presets: [{ id: "finished", kind: "example", thread_id: "example-thread" }],
  }), { status: 200, headers: { "content-type": "application/json" } })));
  render(<LangProvider>{column("example-thread")}</LangProvider>);
  expect(await screen.findByText(banner)).toBeInTheDocument();
  expect(screen.getByText("History")).toHaveAttribute("data-read-only", "true");
  expect(screen.queryByRole("textbox", { name: "conversation input" })).not.toBeInTheDocument();
});

it("restores the composer when switching to an ordinary conversation", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({
    presets: [{ id: "finished", kind: "example", thread_id: "example-thread" }],
  }), { status: 200, headers: { "content-type": "application/json" } })));
  const view = render(<LangProvider>{column("example-thread")}</LangProvider>);
  expect(await screen.findByText("只读示例，不能继续对话")).toBeInTheDocument();
  view.rerender(<LangProvider>{column("ordinary-thread")}</LangProvider>);
  await waitFor(() => expect(screen.getByRole("textbox", { name: "conversation input" })).toBeInTheDocument());
  expect(screen.getByText("History")).toHaveAttribute("data-read-only", "false");
  expect(screen.queryByText("只读示例，不能继续对话")).not.toBeInTheDocument();
});

it("ignores a delayed preset response from the previous conversation", async () => {
  let finishOld: (value: unknown) => void = () => {};
  const oldData = new Promise((resolve) => { finishOld = resolve; });
  const fetchMock = vi.fn()
    .mockResolvedValueOnce({ ok: true, json: () => oldData })
    .mockResolvedValueOnce(new Response(JSON.stringify({ presets: [] }), { status: 200 }));
  vi.stubGlobal("fetch", fetchMock);
  const view = render(<LangProvider>{column("example-thread")}</LangProvider>);
  await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
  view.rerender(<LangProvider>{column("ordinary-thread")}</LangProvider>);
  expect(await screen.findByRole("textbox", { name: "conversation input" })).toBeInTheDocument();
  await act(async () => {
    finishOld({ presets: [{ id: "finished", kind: "example", thread_id: "example-thread" }] });
    await oldData;
  });
  expect(screen.getByRole("textbox", { name: "conversation input" })).toBeInTheDocument();
});


it.each([["1", "true"], ["0", "false"]])("reads demo mode from the response header even with an empty preset list (%s)", async (header, expected) => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({ presets: [] }), {
    status: 200, headers: { "content-type": "application/json", "x-studio-demo": header },
  })));
  render(<LangProvider>{column(null)}</LangProvider>);
  await waitFor(() => expect(screen.getByRole("textbox", { name: "conversation input" })).toHaveAttribute("data-demo-mode", expected));
});
