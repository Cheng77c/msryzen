import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { LangProvider } from "@/i18n";
import { ChatColumn } from "./ChatColumn";

const state = vi.hoisted(() => ({ items: [] as unknown[] }));
vi.mock("use-stick-to-bottom", () => ({
  StickToBottom: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  useStickToBottomContext: () => ({ scrollRef: { current: null }, contentRef: vi.fn(), isAtBottom: true, stopScroll: vi.fn(), scrollToBottom: vi.fn() }),
}));
vi.mock("@/providers/Stream", () => ({ useStreamContext: () => ({ isLoading: false, messages: [], values: {} }) }));
vi.mock("@/hooks/use-file-upload", () => ({ useFileUpload: () => ({ contentBlocks: [], setContentBlocks: vi.fn(), dropRef: { current: null }, removeBlock: vi.fn(), dragOver: false, handlePaste: vi.fn() }) }));
vi.mock("@/hooks/use-skill-picker", () => ({ useSkillPicker: () => ({}) }));
vi.mock("@/lib/session-title", () => ({ useTitleOverrideVersion: vi.fn(), getTitleOverride: vi.fn() }));
vi.mock("./useChatSubmit", () => ({ useChatSubmit: () => ({ firstTokenReceived: false, handleSubmit: vi.fn(), handleCancel: vi.fn(), handleRegenerate: vi.fn() }) }));
vi.mock("./useDefaultProject", () => ({ useDefaultProject: vi.fn() }));
vi.mock("../shell/useMessageWindow", () => ({ useMessageWindow: () => ({ items: state.items }) }));
vi.mock("../shell/HistoryTop", () => ({ HistoryTop: () => null }));
vi.mock("./MessageList", () => ({ MessageList: ({ readOnly }: { readOnly?: boolean }) => <div data-read-only={String(readOnly)}>History</div> }));
vi.mock("./Composer", () => ({ Composer: ({ demoMode }: { demoMode?: boolean | null }) => <textarea aria-label="conversation input" data-demo-mode={String(demoMode)} /> }));
vi.mock("./DemoQueueNotice", () => ({ DemoQueueNotice: () => null }));
vi.mock("./ProjectPicker", () => ({ ProjectPicker: () => null }));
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

const presets = { presets: [{ id: "p", title: { zh: "甲", en: "Case" }, description: { zh: "说明", en: "Text" }, duration_minutes: 3 }] };

it("renders the demo cards after the composer, undocked, on an empty conversation", async () => {
  state.items = [];
  window.localStorage.setItem("td.lang", "en");
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify(presets), { status: 200 })));
  render(<LangProvider>{column("new-thread")}</LangProvider>);
  const input = await screen.findByRole("textbox", { name: "conversation input" });
  const cards = await screen.findByRole("region", { name: "Demo cases" });
  expect(input.compareDocumentPosition(cards) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(screen.getByTestId("empty-state")).toBeInTheDocument();
  expect(input.closest(".sticky")).toBeNull();
});

it("docks the composer at the bottom and hides the cards once the conversation has messages", async () => {
  state.items = [{ type: "human" }];
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify(presets), { status: 200 })));
  render(<LangProvider>{column("started-thread")}</LangProvider>);
  const input = await screen.findByRole("textbox", { name: "conversation input" });
  expect(input.closest(".sticky")).not.toBeNull();
  expect(screen.queryByRole("region", { name: /Demo cases|演示案例/ })).toBeNull();
  expect(screen.queryByTestId("empty-state")).toBeNull();
  expect(screen.getByTestId("workspace-chip")).toHaveAttribute("aria-disabled", "true");
  expect(screen.getByText("会话开始后不能更换工作区")).toBeInTheDocument();
});
