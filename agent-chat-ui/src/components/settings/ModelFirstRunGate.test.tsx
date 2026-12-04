import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { Composer } from "@/components/thread/chat/Composer";
import { EngineReadyProvider } from "@/lib/engine-ready";
import { SettingsButton } from "./SettingsSheet";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));
vi.mock("@/providers/Stream", () => ({ useStreamContext: () => ({ isLoading: false, setApprovalMode: vi.fn() }) }));
vi.mock("@/components/thread/chat/GoalBar", () => ({ GoalBar: () => null }));
vi.mock("@/components/thread/chat/AttentionCard", () => ({ AttentionCard: () => null }));
vi.mock("@/components/thread/chat/PlanTray", () => ({ PlanTray: () => null }));
vi.mock("@/components/thread/chat/TokenMeter", () => ({ TokenMeter: () => null }));
vi.mock("@/components/thread/chat/use-goal-arming", () => ({
  useGoalArming: () => ({
    goalState: null,
    goalOpen: false,
    goalArmed: false,
    setGoalArmed: vi.fn(),
    pendingGoalIdRef: { current: null },
  }),
}));
vi.mock("@/components/thread/workspace-badge", () => ({ WorkspaceBadge: () => null }));
vi.mock("@/components/thread/ContentBlocksPreview", () => ({ ContentBlocksPreview: () => null }));
vi.mock("@/components/thread/ms-file-preview", () => ({ MsFilePreview: () => null }));
vi.mock("@/components/thread/messages/approval/approval-form", () => ({ ApprovalForm: () => null }));
vi.mock("@/components/thread/ms-file-upload", () => ({ abortMsUpload: vi.fn(), MsFilePicker: () => null }));

const makeCaps = () => ({
  tool_calling: true,
  parallel_tool_calls: true,
  vision: false,
  context_window: 128000,
  max_output_tokens: 8192,
  reasoning: "none",
  reasoning_field: null,
  strict_tools: false,
  input_examples: false,
  defer_loading: false,
  prompt_cache: "implicit",
});

const makeRole = () => ({
  protocol: "openai_compat",
  provider: "ollama",
  model: "local-test-model",
  base_url: "http://127.0.0.1:11434/v1",
  api_key: { kind: "none", name: null, set: false, last4: "" },
  timeout: { connect: 10, idle: 120, total: 900 },
  reasoning: { effort: null, display: null },
  capabilities: makeCaps(),
});

const PRESETS = [
  {
    id: "ollama",
    name: "Ollama",
    family: "openai",
    protocol: "openai_compat",
    provider: "ollama",
    base_url: "http://127.0.0.1:11434/v1",
    needs_key: false,
    icon: "ollama",
    timeout: { connect: 10, idle: 120, total: 900 },
    models: [
      {
        id: "local-test-model",
        name: "Local Test Model",
        tool_call: true,
        reasoning: false,
        vision: false,
        context: 128000,
      },
    ],
  },
];

const handleSubmit = vi.fn(() => "sent");

function TestComposer({ threadId = null }: { threadId?: string | null }) {
  const props = {
    threadId,
    threadConfig: { config: { workspace: "/ws/x" }, setWorkspace: vi.fn(), addDataRoot: vi.fn(), isReady: true },
    chatStarted: false,
    input: "hello",
    citedFiles: [],
    removeCited: vi.fn(),
    setInput: vi.fn(),
    skillPicker: { menu: null, textareaRef: { current: null }, onCaretChange: vi.fn(), handleKeyDown: () => false },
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
    dock: { open: false, activeId: "workbench", toggleTab: vi.fn() },
    runningBadgeCount: 0,
    handleSubmit,
    handleCancel: vi.fn(),
  };
  return <Composer {...(props as unknown as Parameters<typeof Composer>[0])} />;
}

function renderApp(threadId: string | null = null) {
  return render(
    <NuqsTestingAdapter>
      <EngineReadyProvider>
        <SettingsButton />
        <TestComposer threadId={threadId} />
      </EngineReadyProvider>
    </NuqsTestingAdapter>,
  );
}

type ConfigPayload = {
  version: 1;
  revision: number;
  roles: Record<string, unknown>;
  usable: boolean;
  status_reason: "ok" | "unconfigured" | "invalid" | "missing_secret";
};

function stubApi(initial: ConfigPayload, onPut?: () => ConfigPayload) {
  let current = initial;
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    if (url === "/api/ok") return new Response(JSON.stringify({ ok: true }), { status: 200 });
    if (method === "GET" && url === "/api/model-config") {
      return new Response(JSON.stringify(current), { status: 200 });
    }
    if (method === "GET" && url === "/api/model-config/presets") {
      return new Response(JSON.stringify(PRESETS), { status: 200 });
    }
    if (method === "PUT" && url === "/api/model-config/roles/main" && onPut) {
      current = onPut();
      return new Response(JSON.stringify(current), { status: 200 });
    }
    return new Response("{}", { status: 404 });
  });
  vi.stubGlobal("fetch", fetchMock);
  return {
    fetchMock,
    setCurrent: (next: ConfigPayload) => {
      current = next;
    },
  };
}

beforeEach(() => {
  vi.clearAllMocks();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("first-run model guidance", () => {
  it("auto-opens settings on models when unusable, shows notice after closing, and re-enables after save", async () => {
    const user = userEvent.setup();
    stubApi(
      { version: 1, revision: 1, roles: {}, usable: false, status_reason: "unconfigured" },
      () => ({
        version: 1,
        revision: 2,
        roles: { main: makeRole(), aux: makeRole() },
        usable: true,
        status_reason: "ok",
      }),
    );

    const { rerender } = renderApp("t1");
    const dialog = await screen.findByRole("dialog", { name: "设置" });
    expect(within(dialog).getByTestId("settings-nav-models")).toHaveAttribute("aria-current", "page");
    const banner = await within(dialog).findByTestId("models-status-banner");
    expect(banner).toHaveAttribute("data-status-reason", "unconfigured");
    expect(banner).toHaveTextContent("请先配置模型服务");

    // Close settings while still unusable -> notice shown, sending disabled.
    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(screen.getByTestId("composer-model-unusable-notice")).toHaveTextContent(
      '尚未配置可用模型。请在“设置 → 模型”中完成配置后再发送消息。',
    );
    const sendBtn = screen.getByTestId("composer-send") as HTMLButtonElement;
    expect(sendBtn.disabled).toBe(true);
    fireEvent.submit(sendBtn.closest("form")!);
    expect(handleSubmit).not.toHaveBeenCalled();

    // Navigating to another thread does NOT reopen settings automatically.
    rerender(
      <NuqsTestingAdapter>
        <EngineReadyProvider>
          <SettingsButton />
          <TestComposer threadId="t2" />
        </EngineReadyProvider>
      </NuqsTestingAdapter>,
    );
    expect(screen.queryByRole("dialog")).toBeNull();

    // Open settings manually, switch to Models, save -> notice gone, sending enabled.
    await user.click(screen.getByRole("button", { name: "设置" }));
    const reopened = await screen.findByRole("dialog", { name: "设置" });
    await user.click(within(reopened).getByTestId("settings-nav-models"));
    const mainCard = await within(reopened).findByTestId("role-card-main");
    await user.click(within(mainCard).getByRole("button", { name: /保存/ }));

    await waitFor(() => expect(within(reopened).queryByTestId("models-status-banner")).toBeNull());
    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    expect(screen.queryByTestId("composer-model-unusable-notice")).toBeNull();
    expect((screen.getByTestId("composer-send") as HTMLButtonElement).disabled).toBe(false);
    fireEvent.submit(screen.getByTestId("composer-send").closest("form")!);
    expect(handleSubmit).toHaveBeenCalledTimes(1);
  });

  it("does not auto-open when backend reports usable=true even if roles object is empty (TS-7)", async () => {
    stubApi({ version: 1, revision: 1, roles: {}, usable: true, status_reason: "ok" });
    renderApp();
    await waitFor(() => expect((screen.getByTestId("composer-send") as HTMLButtonElement).disabled).toBe(false));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(screen.queryByTestId("composer-model-unusable-notice")).toBeNull();
  });

  it("re-reads status on window focus after a save from another tab", async () => {
    const user = userEvent.setup();
    const api = stubApi({
      version: 1,
      revision: 1,
      roles: {},
      usable: false,
      status_reason: "missing_secret",
    });
    renderApp();
    const dialog = await screen.findByRole("dialog", { name: "设置" });
    const banner = await within(dialog).findByTestId("models-status-banner");
    expect(banner).toHaveAttribute("data-status-reason", "missing_secret");
    expect(banner).toHaveTextContent("已配置的模型密钥无法读取，请重新填写密钥或检查环境变量。");

    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(screen.getByTestId("composer-model-unusable-notice")).toBeInTheDocument();

    // Another tab saves a usable config; returning focus refreshes status without reopening settings.
    api.setCurrent({
      version: 1,
      revision: 2,
      roles: { main: makeRole(), aux: makeRole() },
      usable: true,
      status_reason: "ok",
    });
    fireEvent(window, new Event("focus"));

    await waitFor(() => expect(screen.queryByTestId("composer-model-unusable-notice")).toBeNull());
    expect((screen.getByTestId("composer-send") as HTMLButtonElement).disabled).toBe(false);
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("fetches model-config and presets once when first-run settings opens without looping", async () => {
    const api = stubApi({ version: 1, revision: 1, roles: {}, usable: false, status_reason: "unconfigured" });
    renderApp("t1");
    const dialog = await screen.findByRole("dialog", { name: "设置" });
    await within(dialog).findByTestId("role-card-main");

    // Let extra render/microtask cycles settle; a render loop would keep hammering both endpoints.
    await new Promise((resolve) => setTimeout(resolve, 100));

    const calls = api.fetchMock.mock.calls.map(([input, init]) => `${init?.method ?? "GET"} ${String(input)}`);
    const configGets = calls.filter((c) => c === "GET /api/model-config");
    const presetGets = calls.filter((c) => c === "GET /api/model-config/presets");
    expect(configGets.length).toBeLessThanOrEqual(2);
    expect(presetGets).toHaveLength(1);
  });

  it("shows a calm post-save notice when saving an unset env reference (zh)", async () => {
    const user = userEvent.setup();
    const savedState = {
      version: 1,
      revision: 2,
      roles: {
        main: { ...makeRole(), api_key: { kind: "env", name: "MY_HIDDEN_KEY", set: false, last4: "" } },
        aux: { ...makeRole(), api_key: { kind: "env", name: "MY_HIDDEN_KEY", set: false, last4: "" } },
      },
      usable: false,
      status_reason: "missing_secret",
      warnings: [
        {
          path: "models.main.api_key",
          reason: "environment variable 'MY_HIDDEN_KEY' is not set or empty",
          code: "MODEL_ENV_VAR_UNSET",
          env_var: "MY_HIDDEN_KEY",
        },
      ],
    };
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/ok") return new Response(JSON.stringify({ ok: true }), { status: 200 });
      if (method === "GET" && url === "/api/model-config") {
        return new Response(
          JSON.stringify({ version: 1, revision: 1, roles: {}, usable: false, status_reason: "unconfigured" }),
          { status: 200 },
        );
      }
      if (method === "GET" && url === "/api/model-config/presets") {
        return new Response(JSON.stringify(PRESETS), { status: 200 });
      }
      if (method === "PUT" && url === "/api/model-config/roles/main") {
        return new Response(JSON.stringify(savedState), { status: 200 });
      }
      return new Response("{}", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    renderApp("t1");
    const dialog = await screen.findByRole("dialog", { name: "设置" });
    const mainCard = await within(dialog).findByTestId("role-card-main");
    fireEvent.change(within(mainCard).getByLabelText("main 密钥来源"), { target: { value: "env" } });
    fireEvent.change(within(mainCard).getByLabelText("main 环境变量名"), { target: { value: "MY_HIDDEN_KEY" } });
    await user.click(within(mainCard).getByRole("button", { name: /保存/ }));

    const updatedCard = await within(dialog).findByTestId("role-card-main");
    expect(
      await within(updatedCard).findByText(
        "已保存。环境变量 MY_HIDDEN_KEY 当前在 MSRyzen 服务中不可见：请在启动 MSRyzen 的终端中设置该变量，然后执行 msryzen stop 与 msryzen start；也可以改为直接填写密钥。",
      ),
    ).toBeVisible();
    const banner = within(dialog).getByTestId("models-status-banner");
    expect(banner).toHaveAttribute("data-status-reason", "missing_secret");
    expect(banner).toHaveTextContent("MY_HIDDEN_KEY");
  });

  it("renders English post-save notice for an unset env reference when language is en", async () => {
    const user = userEvent.setup();
    window.localStorage.setItem("td.lang", "en");
    const savedState = {
      version: 1,
      revision: 2,
      roles: {
        main: { ...makeRole(), api_key: { kind: "env", name: "MY_HIDDEN_KEY", set: false, last4: "" } },
        aux: { ...makeRole(), api_key: { kind: "env", name: "MY_HIDDEN_KEY", set: false, last4: "" } },
      },
      usable: false,
      status_reason: "missing_secret",
      warnings: [
        {
          path: "models.main.api_key",
          reason: "environment variable 'MY_HIDDEN_KEY' is not set or empty",
          code: "MODEL_ENV_VAR_UNSET",
          env_var: "MY_HIDDEN_KEY",
        },
      ],
    };
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/ok") return new Response(JSON.stringify({ ok: true }), { status: 200 });
      if (method === "GET" && url === "/api/model-config") {
        return new Response(
          JSON.stringify({ version: 1, revision: 1, roles: {}, usable: false, status_reason: "unconfigured" }),
          { status: 200 },
        );
      }
      if (method === "GET" && url === "/api/model-config/presets") {
        return new Response(JSON.stringify(PRESETS), { status: 200 });
      }
      if (method === "PUT" && url === "/api/model-config/roles/main") {
        return new Response(JSON.stringify(savedState), { status: 200 });
      }
      return new Response("{}", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    try {
      const { LangProvider } = await import("@/i18n");
      render(
        <LangProvider>
          <NuqsTestingAdapter>
            <EngineReadyProvider>
              <SettingsButton />
              <TestComposer threadId="t1" />
            </EngineReadyProvider>
          </NuqsTestingAdapter>
        </LangProvider>,
      );
      const dialog = await screen.findByRole("dialog", { name: "Settings" });
      const mainCard = await within(dialog).findByTestId("role-card-main");
      fireEvent.change(within(mainCard).getByLabelText("main Credential source"), { target: { value: "env" } });
      fireEvent.change(within(mainCard).getByLabelText("main Environment variable"), {
        target: { value: "MY_HIDDEN_KEY" },
      });
      await user.click(within(mainCard).getByRole("button", { name: /Save/ }));

      const updatedCard = await within(dialog).findByTestId("role-card-main");
      expect(
        await within(updatedCard).findByText(
          "Saved. Environment variable MY_HIDDEN_KEY is not visible to the MSRyzen service yet: export it in the terminal used to start MSRyzen, then run msryzen stop and msryzen start, or enter the API key directly.",
        ),
      ).toBeVisible();
    } finally {
      window.localStorage.removeItem("td.lang");
    }
  });

  it("skips setup wizard on managed runtime even when wizard_completed=false, opening models only if model unusable", async () => {
    let modelUsable = false;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/ok") return new Response(JSON.stringify({ ok: true }), { status: 200 });
      if (method === "GET" && url === "/api/model-config") {
        return new Response(
          JSON.stringify({
            version: 1,
            revision: 1,
            roles: modelUsable ? { main: makeRole() } : {},
            usable: modelUsable,
            status_reason: modelUsable ? "ok" : "unconfigured",
          }),
          { status: 200 },
        );
      }
      if (method === "GET" && url === "/api/model-config/presets") {
        return new Response(JSON.stringify(PRESETS), { status: 200 });
      }
      if (method === "GET" && url.endsWith("/api/tools/catalog")) {
        return new Response(
          JSON.stringify({
            managed_install_available: true,
            product_version: "0.2.0-beta.1",
            wizard_completed: false,
            scenarios: [{ id: "topdown-default", modules: [], restricted: [], estimated_bytes: 0 }],
            modules: [],
            restricted: [],
          }),
          { status: 200 },
        );
      }
      if (method === "GET" && url.endsWith("/api/tools/tasks")) {
        return new Response(JSON.stringify({ tasks: [] }), { status: 200 });
      }
      if (method === "GET" && url.endsWith("/api/tools/academic-profile")) {
        return new Response(JSON.stringify({ profile: null }), { status: 200 });
      }
      return new Response("{}", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    // Unconfigured model -> opens Settings directly on models, never SetupWizardDialog.
    renderApp("t1");
    const dialog = await screen.findByRole("dialog", { name: "设置" });
    expect(within(dialog).getByTestId("settings-nav-models")).toHaveAttribute("aria-current", "page");
    expect(screen.queryByTestId("setup-wizard-dialog")).toBeNull();

    // Configured model -> enters workbench directly with no dialog or wizard.
    cleanup();
    modelUsable = true;
    renderApp("t1");
    await waitFor(() => expect((screen.getByTestId("composer-send") as HTMLButtonElement).disabled).toBe(false));
    expect(screen.queryByTestId("setup-wizard-dialog")).toBeNull();
    expect(screen.queryByRole("dialog", { name: "设置" })).toBeNull();
  });

  it("displays top ToolsTaskProgressBanner when an active background install task exists", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/ok") return new Response(JSON.stringify({ ok: true }), { status: 200 });
      if (method === "GET" && url === "/api/model-config") {
        return new Response(
          JSON.stringify({ version: 1, revision: 1, roles: { main: makeRole() }, usable: true, status_reason: "ok" }),
          { status: 200 },
        );
      }
      if (method === "GET" && url.endsWith("/api/tools/catalog")) {
        return new Response(
          JSON.stringify({
            managed_install_available: true,
            product_version: "1.0.0",
            wizard_completed: true,
            scenarios: [],
            modules: [],
            restricted: [],
          }),
          { status: 200 },
        );
      }
      if (method === "GET" && url.endsWith("/api/tools/tasks")) {
        return new Response(
          JSON.stringify({
            tasks: [
              {
                task_id: "bg-1",
                kind: "module_install",
                targets: ["wine"],
                status: "running",
                stage: "downloading",
                downloaded_bytes: 50_000_000,
                total_bytes: 100_000_000,
                message: "Downloading wine",
                error_code: null,
                next_step: null,
                official_url: null,
                license_url: null,
                result: null,
                created_at: "",
                updated_at: "",
                finished_at: null,
              },
            ],
          }),
          { status: 200 },
        );
      }
      if (method === "GET" && url.endsWith("/api/tools/academic-profile")) {
        return new Response(JSON.stringify({ profile: null }), { status: 200 });
      }
      if (method === "POST" && url.endsWith("/api/tools/tasks/bg-1/cancel")) {
        return new Response(
          JSON.stringify({
            task_id: "bg-1",
            kind: "module_install",
            targets: ["wine"],
            status: "cancelled",
            stage: "cancelled",
            downloaded_bytes: 50_000_000,
            total_bytes: 100_000_000,
            message: "Cancelled",
            error_code: null,
            next_step: null,
            official_url: null,
            license_url: null,
            result: null,
            created_at: "",
            updated_at: "",
            finished_at: "2026-12-03T00:00:00Z",
          }),
          { status: 200 },
        );
      }
      return new Response("{}", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    renderApp("t1");
    const banner = await screen.findByTestId("tools-task-progress-banner");
    expect(banner).toHaveTextContent("50%");

    fireEvent.click(screen.getByTestId("task-cancel-bg-1"));
    await waitFor(() => expect(screen.queryByTestId("tools-task-progress-banner")).toBeNull());
  });

  it("opens SettingsView on models (not SetupWizardDialog) when unmanaged runtime has unusable model (P1-4)", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/ok") return new Response(JSON.stringify({ ok: true }), { status: 200 });
      if (method === "GET" && url === "/api/model-config") {
        return new Response(
          JSON.stringify({ version: 1, revision: 1, roles: {}, usable: false, status_reason: "unconfigured" }),
          { status: 200 },
        );
      }
      if (method === "GET" && url === "/api/model-config/presets") {
        return new Response(JSON.stringify(PRESETS), { status: 200 });
      }
      if (method === "GET" && url.endsWith("/api/tools/catalog")) {
        return new Response(
          JSON.stringify({
            managed_install_available: false,
            product_version: null,
            wizard_completed: false,
            scenarios: [],
            modules: [],
            restricted: [],
          }),
          { status: 200 },
        );
      }
      if (method === "GET" && url.endsWith("/api/tools/tasks")) {
        return new Response(JSON.stringify({ tasks: [] }), { status: 200 });
      }
      if (method === "GET" && url.endsWith("/api/tools/academic-profile")) {
        return new Response(JSON.stringify({ profile: null }), { status: 200 });
      }
      return new Response("{}", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    renderApp("t1");
    const dialog = await screen.findByRole("dialog", { name: "设置" });
    expect(within(dialog).getByTestId("settings-nav-models")).toHaveAttribute("aria-current", "page");
    expect(screen.queryByTestId("setup-wizard-dialog")).toBeNull();
  });

  it("renders floating ToolsTaskProgressBanner without wrapping children in an overflow-hidden h-screen container (R2 P1-1)", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/ok") return new Response(JSON.stringify({ ok: true }), { status: 200 });
      if (method === "GET" && url === "/api/model-config") {
        return new Response(
          JSON.stringify({ version: 1, revision: 1, roles: { main: makeRole() }, usable: true, status_reason: "ok" }),
          { status: 200 },
        );
      }
      if (method === "GET" && url.endsWith("/api/tools/catalog")) {
        return new Response(
          JSON.stringify({
            managed_install_available: true,
            product_version: "1.0.0",
            wizard_completed: true,
            scenarios: [],
            modules: [],
            restricted: [],
          }),
          { status: 200 },
        );
      }
      if (method === "GET" && url.endsWith("/api/tools/tasks")) {
        return new Response(
          JSON.stringify({
            tasks: [
              {
                task_id: "bg-float",
                kind: "module_install",
                targets: ["wine"],
                status: "running",
                stage: "downloading",
                downloaded_bytes: 20,
                total_bytes: 100,
                message: "Downloading",
                error_code: null,
                next_step: null,
                official_url: null,
                license_url: null,
                result: null,
                created_at: "",
                updated_at: "",
                finished_at: null,
              },
            ],
          }),
          { status: 200 },
        );
      }
      if (method === "GET" && url.endsWith("/api/tools/academic-profile")) {
        return new Response(JSON.stringify({ profile: null }), { status: 200 });
      }
      return new Response("{}", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    renderApp("t1");
    const banner = await screen.findByTestId("tools-task-progress-banner");
    expect(banner.className).toContain("fixed");

    // Ensure children (SettingsButton / Composer) are not wrapped inside an overflow-hidden h-screen clipping div.
    const settingsBtn = screen.getByTestId("settings-open");
    let cur: HTMLElement | null = settingsBtn.parentElement;
    while (cur && cur !== document.body) {
      expect(cur.className.includes("h-screen") && cur.className.includes("overflow-hidden")).toBe(false);
      cur = cur.parentElement;
    }
  });
});
