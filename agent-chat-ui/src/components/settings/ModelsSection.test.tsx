import { StrictMode } from "react";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ModelsSection } from "./ModelsSection";

vi.mock("@/i18n/models", () => ({ useModelsT: () => (key: string) => key }));

const makeCaps = (overrides: Record<string, unknown> = {}) => ({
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
  ...overrides,
});

const makeRole = (overrides: Record<string, unknown> = {}) => ({
  protocol: "openai_compat",
  provider: "deepseek",
  model: "deepseek-chat",
  base_url: "https://api.deepseek.com",
  api_key: { kind: "secret", name: "main-key", set: true, last4: "1234" },
  timeout: { connect: 10, idle: 120, total: 900 },
  reasoning: { effort: null, display: null },
  capabilities: makeCaps(),
  ...overrides,
});

const presets = [
  {
    id: "anthropic",
    name: "Anthropic",
    family: "anthropic",
    protocol: "anthropic",
    provider: "anthropic",
    base_url: "https://api.anthropic.com",
    needs_key: true,
    icon: "anthropic",
    timeout: { connect: 10, idle: 240, total: 900 },
    models: [
      {
        id: "claude-haiku-5-5",
        name: "Claude Haiku",
        tool_call: true,
        reasoning: true,
        vision: true,
        context: 1_000_000,
        output: 32_000,
      },
    ],
  },
  {
    id: "deepseek",
    name: "DeepSeek",
    family: "openai",
    protocol: "openai_compat",
    provider: "deepseek",
    base_url: "https://api.deepseek.com",
    needs_key: true,
    icon: "deepseek",
    timeout: { connect: 10, idle: 120, total: 900 },
    models: [
      {
        id: "chat-a",
        name: "Chat A",
        tool_call: true,
        reasoning: false,
        vision: false,
        context: 64_000,
      },
    ],
  },
];

type Call = { method: string; url: string; headers?: Record<string, string>; body: Record<string, unknown> | undefined };
let calls: Call[];
let routes: Record<string, (body: Record<string, unknown> | undefined, headers: Record<string, string>) => { status?: number; body?: unknown }>;

beforeEach(() => {
  calls = [];
  const main = makeRole();
  const aux = makeRole({ model: "deepseek-chat" });
  routes = {
    "GET /api/model-config": () => ({ body: { version: 1, revision: 2, roles: { main, aux } } }),
    "GET /api/model-config/presets": () => ({ body: presets }),
  };
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init: RequestInit = {}) => {
      const method = init.method ?? "GET";
      const headers = (init.headers as Record<string, string>) ?? {};
      const body = init.body ? (JSON.parse(init.body as string) as Record<string, unknown>) : undefined;
      calls.push({ method, url, headers, body });
      const route = routes[`${method} ${url}`];
      if (!route) return new Response("{}", { status: 404 });
      const { status = 200, body: out } = route(body, headers);
      return new Response(JSON.stringify(out ?? {}), { status });
    }),
  );
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const sent = (method: string, url: string) => calls.filter((c) => c.method === method && c.url === url);

describe("role-based model settings", () => {
  it("renders main, aux, and unconfigured vision cards with masked key suffixes only", async () => {
    render(<ModelsSection />);
    await screen.findByTestId("role-card-main");
    expect(screen.getByTestId("role-card-aux")).toBeInTheDocument();
    expect(screen.getByTestId("key-state-main")).toHaveTextContent("••••1234");
    expect(screen.getByRole("button", { name: "configureVision" })).toBeVisible();
  });

  it("saves main with If-Match, populates aux on bootstrap, and clears entered secret", async () => {
    routes["GET /api/model-config"] = () => ({ body: { version: 1, revision: 1, roles: {} } });
    routes["PUT /api/model-config/roles/main"] = () => ({
      body: {
        version: 1,
        revision: 2,
        roles: {
          main: makeRole({ api_key: { kind: "secret", name: "main-key", set: true, last4: "9999" } }),
          aux: makeRole({ api_key: { kind: "secret", name: "main-key", set: true, last4: "9999" } }),
        },
      },
    });
    render(<ModelsSection />);
    const mainCard = await screen.findByTestId("role-card-main");
    fireEvent.change(within(mainCard).getByLabelText("main apiKey"), { target: { value: "sk-secret-9999" } });
    fireEvent.click(within(mainCard).getByRole("button", { name: "save main" }));
    await waitFor(() => expect(sent("PUT", "/api/model-config/roles/main")).toHaveLength(1));
    expect(sent("PUT", "/api/model-config/roles/main")[0].headers?.["If-Match"]).toBe("1");
    expect(sent("PUT", "/api/model-config/roles/main")[0].body?.api_key_value).toBe("sk-secret-9999");
    expect(document.body.innerHTML).not.toContain("sk-secret-9999");
    expect(await screen.findByTestId("key-state-main")).toHaveTextContent("••••9999");
  });

  it("warns before sending a saved secret to a changed or plain-http URL", async () => {
    routes["PUT /api/model-config/roles/main"] = (body) => ({
      body: { version: 1, revision: 3, roles: { main: makeRole({ base_url: body?.base_url }), aux: makeRole() } },
    });
    render(<ModelsSection />);
    const mainCard = await screen.findByTestId("role-card-main");
    fireEvent.change(within(mainCard).getByLabelText("main baseUrl"), {
      target: { value: "http://proxy.example.test/v1" },
    });
    fireEvent.click(within(mainCard).getByRole("button", { name: "save main" }));
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("urlKeyWarn")).toBeVisible();
    expect(within(dialog).getByText("httpWarn")).toBeVisible();
    fireEvent.click(within(dialog).getByRole("button", { name: "confirm" }));
    await waitFor(() => expect(sent("PUT", "/api/model-config/roles/main")).toHaveLength(1));
  });

  it("fetches remote models cleanly under StrictMode and selects one candidate", async () => {
    routes["POST /api/model-config/remote-models"] = () => ({
      body: {
        models: [
          {
            id: "m-remote",
            name: "Remote Chat",
            chat: true,
            in_catalog: false,
            tool_call: false,
            vision: true,
            reasoning: null,
            context_window: 64_000,
          },
        ],
      },
    });
    render(
      <StrictMode>
        <ModelsSection />
      </StrictMode>,
    );
    const mainCard = await screen.findByTestId("role-card-main");
    fireEvent.click(within(mainCard).getByRole("button", { name: "fetchModels" }));
    const dialog = await screen.findByRole("dialog", { name: "candidatesTitle" });
    fireEvent.click(await within(dialog).findByText("Remote Chat"));
    expect(within(mainCard).getByLabelText("main modelId")).toHaveValue("m-remote");
    expect(sent("POST", "/api/model-config/remote-models")).toHaveLength(1);
  });

  it("edits capabilities via CapsDialog, checks connection with latencies, and deletes vision role", async () => {
    routes["GET /api/model-config"] = () => ({
      body: { version: 1, revision: 4, roles: { main: makeRole(), aux: makeRole(), vision: makeRole({ model: "v-1" }) } },
    });
    routes["POST /api/model-config/check"] = () => ({
      body: {
        connection: { ok: true, latency_ms: 33 },
        tool_call: { ok: false, error: "tool failed" },
      },
    });
    routes["DELETE /api/model-config/roles/vision"] = () => ({
      body: { version: 1, revision: 5, roles: { main: makeRole(), aux: makeRole() } },
    });
    render(<ModelsSection />);
    const mainCard = await screen.findByTestId("role-card-main");
    fireEvent.click(within(mainCard).getByRole("button", { name: "editCaps main" }));
    const capsDialog = await screen.findByRole("dialog", { name: "editCaps" });
    fireEvent.change(within(capsDialog).getByLabelText("capVision"), { target: { value: "1" } });
    fireEvent.click(within(capsDialog).getByRole("button", { name: "save" }));
    expect(within(mainCard).getByText("capVision")).toBeVisible();

    fireEvent.click(within(mainCard).getByRole("button", { name: "checkConnection main" }));
    expect(await within(mainCard).findByText("checkConn：checkOk · 33 ms")).toBeVisible();
    expect(within(mainCard).getByText("checkTools：checkFail · tool failed")).toBeVisible();

    const visionCard = screen.getByTestId("role-card-vision");
    fireEvent.click(within(visionCard).getByRole("button", { name: "removeVision" }));
    fireEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "confirm" }));
    await waitFor(() => expect(sent("DELETE", "/api/model-config/roles/vision")).toHaveLength(1));
    expect(sent("DELETE", "/api/model-config/roles/vision")[0].headers?.["If-Match"]).toBe("4");
  });

  it.each([
    ["unconfigured", "firstRunTitle", "firstRunDesc"],
    ["invalid", "statusInvalid", null],
    ["missing_secret", "statusMissingSecret", null],
  ] as const)("renders the %s status banner when unusable", async (reason, expectedKey, extraKey) => {
    routes["GET /api/model-config"] = () => ({
      body: { version: 1, revision: 1, roles: {}, usable: false, status_reason: reason },
    });
    render(<ModelsSection />);
    const banner = await screen.findByTestId("models-status-banner");
    expect(banner).toHaveAttribute("data-status-reason", reason);
    expect(banner).toHaveTextContent(expectedKey);
    if (extraKey) expect(banner).toHaveTextContent(extraKey);
  });

  it("hides the status banner when usable=true", async () => {
    routes["GET /api/model-config"] = () => ({
      body: {
        version: 1,
        revision: 2,
        roles: { main: makeRole(), aux: makeRole() },
        usable: true,
        status_reason: "ok",
      },
    });
    render(<ModelsSection />);
    await screen.findByTestId("role-card-main");
    expect(screen.queryByTestId("models-status-banner")).toBeNull();
  });
});
