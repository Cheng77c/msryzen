import React from "react";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LANG_STORAGE_KEY, LangProvider } from "@/i18n";
import { loadRegistry, registryCache, resetToolRegistry } from "@/lib/tool-registry/registry";
import type {
  AcademicProfile,
  CatalogModuleSpec,
  RestrictedToolCatalogSpec,
  ToolTaskSnapshot,
  ToolsCatalog,
} from "@/lib/tool-registry/setup";
import { refreshCatalogStore, refreshTasksStore, resetToolSetupStore } from "@/lib/tool-registry/setup-store";
import StreamContext from "@/providers/Stream";
import { ToolSetupCard } from "./ToolSetupCard";

function jsonResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeModule(overrides: Partial<CatalogModuleSpec> = {}): CatalogModuleSpec {
  return {
    name: "bottomup-open",
    version: "1.0.0",
    digest: "sha256:mod1",
    size_bytes: 120_000_000,
    depends: [],
    default: false,
    installed: false,
    vendor_licenses: [],
    vendor_license_notices: {},
    tools: [{ name: "sage", version: "0.14.7", license: "MIT" }],
    ...overrides,
  };
}

function makeRestricted(overrides: Partial<RestrictedToolCatalogSpec> = {}): RestrictedToolCatalogSpec {
  return {
    name: "msfragger",
    version: "4.4",
    acquire: "nesvilab_upgrader",
    requires: ["java21"],
    license_url: "https://msfragger-upgrader.nesvilab.org/msfragger/LICENSE-ACADEMIC.pdf",
    official_url: "https://msfragger.nesvilab.org/",
    download_url: null,
    register_url: null,
    endpoint: "https://msfragger-upgrader.nesvilab.org/upgrader/",
    agreements: [
      {
        id: "academic",
        field: "transfer",
        value: "academic",
        label: "MSFragger Academic License",
        url: "https://msfragger-upgrader.nesvilab.org/msfragger/LICENSE-ACADEMIC.pdf",
      },
    ],
    allowed_download_hosts: ["msfragger-upgrader.nesvilab.org"],
    installed: false,
    installed_version: null,
    binary_path: null,
    linked: false,
    bound_tools: ["msfragger-closed"],
    ...overrides,
  };
}

function makeTask(overrides: Partial<ToolTaskSnapshot> = {}): ToolTaskSnapshot {
  return {
    task_id: "task-1",
    kind: "module_install",
    targets: ["bottomup-open"],
    status: "running",
    stage: "downloading",
    downloaded_bytes: 60_000_000,
    total_bytes: 120_000_000,
    message: "Downloading bottomup-open",
    error_code: null,
    next_step: null,
    official_url: null,
    license_url: null,
    result: null,
    created_at: "2026-12-03T00:00:00Z",
    updated_at: "2026-12-03T00:00:05Z",
    finished_at: null,
    ...overrides,
  };
}

type MockBackendState = {
  catalog: ToolsCatalog;
  tasks: ToolTaskSnapshot[];
  profile: AcademicProfile | null;
  registryTools?: Array<{
    name: string;
    label: string;
    summary: string;
    family: string[];
    version: string;
    origin: "builtin" | "workspace";
    enabled?: boolean;
    available: boolean;
    state: string;
    unavailable_reason: string | null;
    multi_parent: string;
    inputs: [];
    outputs: [];
  }>;
  failCatalog?: boolean;
  onInstallModules?: (body: unknown) => ToolTaskSnapshot;
  onCancelTask?: (taskId: string) => ToolTaskSnapshot;
  onScanDir?: (body: unknown) => unknown;
};

function makeRegistryTool(
  overrides: Partial<NonNullable<MockBackendState["registryTools"]>[number]> & { name: string },
): NonNullable<MockBackendState["registryTools"]>[number] {
  return {
    label: overrides.name,
    summary: `${overrides.name} summary`,
    family: ["bottom-up"],
    version: "1.0.0",
    origin: "builtin",
    available: true,
    state: "ok",
    unavailable_reason: null,
    multi_parent: "none",
    inputs: [],
    outputs: [],
    ...overrides,
  };
}

function installMockFetch(state: MockBackendState) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = (init?.method ?? "GET").toUpperCase();
    if (url.endsWith("/api/tools/catalog")) {
      if (state.failCatalog) {
        return jsonResponse(503, { error_code: "CATALOG_UNAVAILABLE", message: "Backend temporarily unavailable" });
      }
      return jsonResponse(200, state.catalog);
    }
    if (url.endsWith("/api/tools/tasks")) {
      return jsonResponse(200, { tasks: state.tasks });
    }
    if (url.endsWith("/api/tools/academic-profile")) {
      return jsonResponse(200, { profile: state.profile });
    }
    if (method === "POST" && url.endsWith("/api/tools/modules/install")) {
      const body = init?.body ? JSON.parse(String(init.body)) : {};
      const snap = state.onInstallModules
        ? state.onInstallModules(body)
        : makeTask({ targets: body.modules ?? ["bottomup-open"], status: "running" });
      state.tasks = [snap, ...state.tasks.filter((t) => t.task_id !== snap.task_id)];
      return jsonResponse(202, snap);
    }
    if (method === "POST" && /\/api\/tools\/tasks\/[^/]+\/cancel$/.test(url)) {
      const taskId = url.split("/").slice(-2)[0];
      const snap = state.onCancelTask
        ? state.onCancelTask(taskId)
        : makeTask({ task_id: taskId, status: "cancelled", stage: "cancelled" });
      state.tasks = state.tasks.map((t) => (t.task_id === taskId ? snap : t));
      return jsonResponse(200, snap);
    }
    if (method === "POST" && url.endsWith("/api/tools/scan-dir")) {
      const body = init?.body ? JSON.parse(String(init.body)) : {};
      const payload = state.onScanDir
        ? state.onScanDir(body)
        : { root: body.path, candidates: [], scanned_entries: 1, truncated: false, timed_out: false };
      return jsonResponse(200, payload);
    }
    if (url.endsWith("/api/tools") || /\/api\/tools\?thread_id=/.test(url)) {
      return jsonResponse(200, {
        rev: "rev-1",
        tools: state.registryTools ?? [],
        invalid: [],
      });
    }
    return jsonResponse(404, { detail: `unhandled ${method} ${url}` });
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

type StreamOverride = {
  isLoading?: boolean;
  interrupt?: unknown;
  submit?: ReturnType<typeof vi.fn>;
};

function renderWithProviders(
  ui: React.ReactElement,
  opts: { lang?: "zh" | "en"; stream?: StreamOverride | null } = {},
) {
  const { lang = "en", stream } = opts;
  window.localStorage.setItem(LANG_STORAGE_KEY, lang);
  const content = stream === null
    ? ui
    : (
        <StreamContext.Provider
          value={{
            isLoading: stream?.isLoading ?? false,
            interrupt: stream?.interrupt,
            submit: stream?.submit ?? vi.fn(),
          } as never}
        >
          {ui}
        </StreamContext.Provider>
      );
  return render(<LangProvider>{content}</LangProvider>);
}

beforeEach(() => {
  resetToolSetupStore();
  resetToolRegistry();
  window.localStorage.clear();
});

afterEach(() => {
  cleanup();
  resetToolSetupStore();
  resetToolRegistry();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("ToolSetupCard", () => {
  it("loads authoritative live catalog state and installs a missing module without vendor licenses", async () => {
    const installSpy = vi.fn((body: unknown) => {
      const req = body as { modules: string[]; accepted_vendor_licenses?: string[] };
      return makeTask({ task_id: "mod-install-1", targets: req.modules, status: "running" });
    });
    installMockFetch({
      catalog: {
        managed_install_available: true,
        product_version: "1.0.0",
        wizard_completed: true,
        scenarios: [],
        modules: [makeModule({ name: "bottomup-open", installed: false })],
        restricted: [makeRestricted({ name: "msfragger", installed: false })],
      },
      tasks: [],
      profile: null,
      onInstallModules: installSpy,
    });

    renderWithProviders(
      <ToolSetupCard
        modules={["bottomup-open", "bottomup-open"]}
        tools={["msfragger"]}
        context="Required for bottom-up peptide identification."
      />,
    );

    expect(await screen.findByText("Required for bottom-up peptide identification.")).toBeInTheDocument();
    expect(screen.getAllByTestId("setup-card-module-bottomup-open")).toHaveLength(1);
    expect(screen.getByTestId("setup-card-tool-msfragger")).toBeInTheDocument();
    expect(screen.queryByTestId("setup-card-continue")).toBeNull();

    fireEvent.click(screen.getByTestId("setup-card-install-module-bottomup-open"));
    await waitFor(() => expect(installSpy).toHaveBeenCalledTimes(1));
    expect(installSpy).toHaveBeenCalledWith({
      modules: ["bottomup-open"],
      accepted_vendor_licenses: [],
    });
  });

  it("gates module installation behind explicit VendorLicenseChecklist confirmation", async () => {
    const installSpy = vi.fn((body: unknown) => {
      const req = body as { modules: string[] };
      return makeTask({ task_id: "mod-vendor-1", targets: req.modules, status: "running" });
    });
    installMockFetch({
      catalog: {
        managed_install_available: true,
        product_version: "1.0.0",
        wizard_completed: true,
        scenarios: [],
        modules: [
          makeModule({
            name: "topdown",
            installed: false,
            vendor_licenses: ["thermo"],
            vendor_license_notices: {
              thermo: { summary: "Thermo RawFileReader license", copyright: "Thermo Fisher" },
            },
          }),
        ],
        restricted: [],
      },
      tasks: [],
      profile: null,
      onInstallModules: installSpy,
    });

    renderWithProviders(<ToolSetupCard modules={["topdown"]} />);

    const installBtn = await screen.findByTestId("setup-card-install-module-topdown");
    fireEvent.click(installBtn);

    expect(await screen.findByTestId("setup-card-vendor-dialog")).toBeInTheDocument();
    expect(installSpy).not.toHaveBeenCalled();

    const confirmBtn = screen.getByTestId("setup-card-vendor-confirm-submit");
    expect(confirmBtn).toBeDisabled();

    fireEvent.click(screen.getByTestId("setup-card-vendor-thermo"));
    expect(confirmBtn).toBeEnabled();
    fireEvent.click(confirmBtn);

    await waitFor(() => expect(installSpy).toHaveBeenCalledTimes(1));
    expect(installSpy).toHaveBeenCalledWith({
      modules: ["topdown"],
      accepted_vendor_licenses: ["thermo"],
    });
  });

  it("opens RestrictedAcquireDialog for a missing restricted tool and ScanDirectoryDialog on demand", async () => {
    installMockFetch({
      catalog: {
        managed_install_available: true,
        product_version: "1.0.0",
        wizard_completed: true,
        scenarios: [],
        modules: [makeModule({ name: "java21", installed: true })],
        restricted: [makeRestricted({ name: "msfragger", installed: false })],
      },
      tasks: [],
      profile: null,
    });

    renderWithProviders(<ToolSetupCard tools={["msfragger"]} />);

    fireEvent.click(await screen.findByTestId("setup-card-acquire-msfragger"));
    expect(await screen.findByTestId("restricted-acquire-dialog")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByTestId("restricted-acquire-dialog")).toBeNull());

    fireEvent.click(screen.getByTestId("setup-card-scan-dir"));
    expect(await screen.findByTestId("scan-directory-dialog")).toBeInTheDocument();
  });

  it("hides install and acquire buttons in unmanaged runtime while keeping live status and scan", async () => {
    installMockFetch({
      catalog: {
        managed_install_available: false,
        product_version: null,
        wizard_completed: false,
        scenarios: [],
        modules: [],
        restricted: [makeRestricted({ name: "msfragger", installed: false })],
      },
      tasks: [],
      profile: null,
    });

    renderWithProviders(<ToolSetupCard modules={["bottomup-open"]} tools={["msfragger"]} />);

    expect(await screen.findByTestId("setup-card-unmanaged-notice")).toBeInTheDocument();
    expect(screen.queryByTestId("setup-card-install-module-bottomup-open")).toBeNull();
    expect(screen.queryByTestId("setup-card-acquire-msfragger")).toBeNull();
    expect(screen.getByTestId("setup-card-scan-dir")).toBeInTheDocument();
    expect(screen.queryByTestId("setup-card-continue")).toBeNull();
  });

  it("never marks an unknown tool or module as ready", async () => {
    installMockFetch({
      catalog: {
        managed_install_available: true,
        product_version: "1.0.0",
        wizard_completed: true,
        scenarios: [],
        modules: [makeModule({ name: "bottomup-open", installed: true })],
        restricted: [makeRestricted({ name: "msfragger", installed: true })],
      },
      tasks: [],
      profile: null,
    });

    renderWithProviders(
      <ToolSetupCard modules={["bottomup-open"]} tools={["nonexistent_engine_xyz"]} />,
    );

    const unknownRow = await screen.findByTestId("setup-card-tool-nonexistent_engine_xyz");
    expect(unknownRow.querySelector('[data-status="unknown"]')).not.toBeNull();
    expect(screen.queryByTestId("setup-card-all-ready")).toBeNull();
    expect(screen.queryByTestId("setup-card-continue")).toBeNull();
  });

  it("shows live task progress with cancel and transitions to allReady with Continue Analysis", async () => {
    const cancelSpy = vi.fn((taskId: string) =>
      makeTask({ task_id: taskId, status: "cancelled", stage: "cancelled" }),
    );
    const submitSpy = vi.fn();
    const backend: MockBackendState = {
      catalog: {
        managed_install_available: true,
        product_version: "1.0.0",
        wizard_completed: true,
        scenarios: [],
        modules: [makeModule({ name: "bottomup-open", installed: false })],
        restricted: [makeRestricted({ name: "msfragger", installed: true })],
      },
      tasks: [makeTask({ task_id: "active-1", targets: ["bottomup-open"], status: "running" })],
      profile: null,
      onCancelTask: cancelSpy,
    };
    installMockFetch(backend);

    renderWithProviders(
      <ToolSetupCard modules={["bottomup-open"]} tools={["msfragger"]} />,
      { lang: "en", stream: { isLoading: false, submit: submitSpy } },
    );

    expect(await screen.findByTestId("task-row-active-1")).toBeInTheDocument();
    expect(screen.queryByTestId("setup-card-continue")).toBeNull();

    fireEvent.click(screen.getByTestId("task-cancel-active-1"));
    await waitFor(() => expect(cancelSpy).toHaveBeenCalledWith("active-1"));

    // Simulate live backend update once module installation completes.
    backend.catalog = {
      ...backend.catalog,
      modules: [makeModule({ name: "bottomup-open", installed: true })],
    };
    backend.tasks = [
      makeTask({ task_id: "active-1", targets: ["bottomup-open"], status: "completed", stage: "done" }),
    ];
    await act(async () => {
      await refreshCatalogStore();
      await refreshTasksStore();
    });

    expect(await screen.findByTestId("setup-card-all-ready")).toBeInTheDocument();
    const continueBtn = screen.getByTestId("setup-card-continue");
    expect(continueBtn).toBeEnabled();

    fireEvent.click(continueBtn);
    expect(submitSpy).toHaveBeenCalledTimes(1);
    const [payload] = submitSpy.mock.calls[0];
    expect(payload.messages).toHaveLength(1);
    expect(payload.messages[0].type).toBe("human");
    expect(payload.messages[0].content).toBe(
      "The required tools are now configured and ready. Please continue the analysis.",
    );
    expect(continueBtn).toBeDisabled();
  });

  it("disables Continue Analysis while stream is loading and renders zh copy cleanly", async () => {
    const submitSpy = vi.fn();
    installMockFetch({
      catalog: {
        managed_install_available: true,
        product_version: "1.0.0",
        wizard_completed: true,
        scenarios: [],
        modules: [makeModule({ name: "bottomup-open", installed: true })],
        restricted: [],
      },
      tasks: [],
      profile: null,
    });

    renderWithProviders(<ToolSetupCard modules={["bottomup-open"]} />, {
      lang: "zh",
      stream: { isLoading: true, submit: submitSpy },
    });

    const continueBtn = await screen.findByTestId("setup-card-continue");
    expect(continueBtn).toBeDisabled();
    expect(screen.getByTestId("setup-card-all-ready")).toHaveTextContent("全部就绪");
    fireEvent.click(continueBtn);
    expect(submitSpy).not.toHaveBeenCalled();
  });

  it("summarizes missing catalog items when tools and modules props are omitted", async () => {
    installMockFetch({
      catalog: {
        managed_install_available: true,
        product_version: "1.0.0",
        wizard_completed: true,
        scenarios: [],
        modules: [
          makeModule({ name: "bottomup-open", installed: true }),
          makeModule({ name: "topdown", installed: false }),
        ],
        restricted: [makeRestricted({ name: "msfragger", installed: false })],
      },
      tasks: [],
      profile: null,
    });

    renderWithProviders(<ToolSetupCard />);

    expect(await screen.findByTestId("setup-card-module-topdown")).toBeInTheDocument();
    expect(screen.getByTestId("setup-card-tool-msfragger")).toBeInTheDocument();
    expect(screen.queryByTestId("setup-card-continue")).toBeNull();
  });

  it("preserves active thread registry cache and workspace-local tools instead of resetting to null", async () => {
    const fetchMock = installMockFetch({
      catalog: {
        managed_install_available: true,
        product_version: "1.0.0",
        wizard_completed: true,
        scenarios: [],
        modules: [],
        restricted: [],
      },
      tasks: [],
      profile: null,
      registryTools: [
        makeRegistryTool({ name: "ws-custom-tool", origin: "workspace", available: true, state: "ok" }),
      ],
    });
    window.history.replaceState({}, "", "/?threadId=t-active");
    await loadRegistry("t-active");
    expect(registryCache.threadId).toBe("t-active");
    expect(registryCache.byName["ws-custom-tool"]).toBeDefined();

    renderWithProviders(<ToolSetupCard tools={["ws-custom-tool"]} />);

    const wsRow = await screen.findByTestId("setup-card-tool-ws-custom-tool");
    expect(wsRow.querySelector('[data-status="ready"]')).not.toBeNull();
    expect(registryCache.threadId).toBe("t-active");
    expect(registryCache.byName["ws-custom-tool"]).toBeDefined();
    const unthreadedCalls = fetchMock.mock.calls.filter(([u]) => String(u).endsWith("/api/tools"));
    expect(unthreadedCalls).toHaveLength(0);
    window.history.replaceState({}, "", "/");
  });

  it("maps bound restricted tool names both ways (msfragger-closed <-> msfragger)", async () => {
    installMockFetch({
      catalog: {
        managed_install_available: true,
        product_version: "1.0.0",
        wizard_completed: true,
        scenarios: [],
        modules: [makeModule({ name: "java21", installed: true })],
        restricted: [
          makeRestricted({
            name: "msfragger",
            installed: false,
            bound_tools: ["msfragger-closed"],
          }),
        ],
      },
      tasks: [],
      profile: null,
      registryTools: [
        makeRegistryTool({
          name: "msfragger-closed",
          label: "MSFragger",
          available: false,
          state: "missing",
          unavailable_reason: "Binary not installed",
        }),
      ],
    });

    renderWithProviders(<ToolSetupCard tools={["msfragger-closed"]} />);

    const acquireBtn = await screen.findByTestId("setup-card-acquire-msfragger-closed");
    fireEvent.click(acquireBtn);
    expect(await screen.findByTestId("restricted-acquire-dialog")).toBeInTheDocument();
  });

  it("treats PATH-detected restricted tool as ready when live registry reports ok", async () => {
    installMockFetch({
      catalog: {
        managed_install_available: true,
        product_version: "1.0.0",
        wizard_completed: true,
        scenarios: [],
        modules: [],
        restricted: [
          makeRestricted({
            name: "msfragger",
            installed: false,
            bound_tools: ["msfragger-closed"],
          }),
        ],
      },
      tasks: [],
      profile: null,
      registryTools: [
        makeRegistryTool({
          name: "msfragger-closed",
          label: "MSFragger",
          available: true,
          state: "ok",
        }),
      ],
    });

    renderWithProviders(<ToolSetupCard tools={["msfragger"]} />);

    expect(await screen.findByTestId("setup-card-all-ready")).toBeInTheDocument();
    const row = screen.getByTestId("setup-card-tool-msfragger");
    expect(row.querySelector('[data-status="ready"]')).not.toBeNull();
    expect(screen.getByTestId("setup-card-continue")).toBeEnabled();
  });

  it("never marks installed-but-broken or disabled tools as ready", async () => {
    installMockFetch({
      catalog: {
        managed_install_available: true,
        product_version: "1.0.0",
        wizard_completed: true,
        scenarios: [],
        modules: [makeModule({ name: "bottomup-open", installed: true })],
        restricted: [
          makeRestricted({
            name: "msfragger",
            installed: true,
            bound_tools: ["msfragger-closed"],
          }),
        ],
      },
      tasks: [],
      profile: null,
      registryTools: [
        makeRegistryTool({
          name: "msfragger-closed",
          label: "MSFragger",
          available: false,
          state: "broken",
          unavailable_reason: "Java 21 runtime missing",
        }),
        makeRegistryTool({
          name: "sage",
          label: "Sage",
          enabled: false,
          available: false,
          state: "disabled",
          unavailable_reason: "Disabled in Settings",
        }),
      ],
    });

    renderWithProviders(<ToolSetupCard tools={["msfragger", "sage"]} />);

    const msfRow = await screen.findByTestId("setup-card-tool-msfragger");
    expect(msfRow.querySelector('[data-status="ready"]')).toBeNull();
    expect(msfRow).toHaveTextContent("Java 21 runtime missing");
    const sageRow = screen.getByTestId("setup-card-tool-sage");
    expect(sageRow.querySelector('[data-status="ready"]')).toBeNull();
    expect(sageRow).toHaveTextContent("Disabled in Settings");
    expect(screen.queryByTestId("setup-card-all-ready")).toBeNull();
    expect(screen.queryByTestId("setup-card-continue")).toBeNull();
  });

  it("recovers Continue Analysis button when stream.submit fails synchronously or rejects", async () => {
    const failingSubmit = vi.fn(() => Promise.reject(new Error("network drop")));
    installMockFetch({
      catalog: {
        managed_install_available: true,
        product_version: "1.0.0",
        wizard_completed: true,
        scenarios: [],
        modules: [makeModule({ name: "bottomup-open", installed: true })],
        restricted: [],
      },
      tasks: [],
      profile: null,
    });

    renderWithProviders(<ToolSetupCard modules={["bottomup-open"]} />, {
      lang: "en",
      stream: { isLoading: false, submit: failingSubmit },
    });

    const continueBtn = await screen.findByTestId("setup-card-continue");
    fireEvent.click(continueBtn);
    await waitFor(() => expect(continueBtn).toBeEnabled());
    expect(failingSubmit).toHaveBeenCalledTimes(1);
  });

  it("surfaces post-settlement catalog refresh error with Retry and uses unique testids for module vs tool install buttons", async () => {
    const backend: MockBackendState = {
      catalog: {
        managed_install_available: true,
        product_version: "1.0.0",
        wizard_completed: true,
        scenarios: [],
        modules: [makeModule({ name: "bottomup-open", installed: false })],
        restricted: [],
      },
      tasks: [],
      profile: null,
    };
    installMockFetch(backend);

    renderWithProviders(<ToolSetupCard modules={["bottomup-open"]} tools={["sage"]} />);

    expect(await screen.findByTestId("setup-card-install-module-bottomup-open")).toBeInTheDocument();
    expect(screen.getByTestId("setup-card-install-tool-sage")).toBeInTheDocument();

    backend.failCatalog = true;
    await act(async () => {
      await refreshCatalogStore();
    });

    expect(await screen.findByTestId("setup-card-refresh-error")).toBeInTheDocument();
    backend.failCatalog = false;
    fireEvent.click(screen.getByTestId("setup-card-refresh-retry"));
    await waitFor(() => expect(screen.queryByTestId("setup-card-refresh-error")).toBeNull());
  });

  it("treats modules with satisfied_by_host as ready unless a conflicting broken registry entry exists", async () => {
    installMockFetch({
      catalog: {
        managed_install_available: true,
        product_version: "1.0.0",
        wizard_completed: true,
        scenarios: [],
        modules: [makeModule({ name: "sage", installed: false, satisfied_by_host: true })],
        restricted: [],
      },
      tasks: [],
      profile: null,
      registryTools: [],
    });

    const first = renderWithProviders(<ToolSetupCard modules={["sage"]} tools={["sage"]} />);
    expect(await screen.findByTestId("setup-card-all-ready")).toBeInTheDocument();
    expect(screen.queryByTestId("setup-card-install-module-sage")).toBeNull();
    first.unmount();

    resetToolSetupStore();
    resetToolRegistry();

    installMockFetch({
      catalog: {
        managed_install_available: true,
        product_version: "1.0.0",
        wizard_completed: true,
        scenarios: [],
        modules: [makeModule({ name: "sage", installed: false, satisfied_by_host: true })],
        restricted: [],
      },
      tasks: [],
      profile: null,
      registryTools: [
        makeRegistryTool({
          name: "sage",
          available: false,
          state: "broken",
          unavailable_reason: "Configured binary missing",
        }),
      ],
    });

    renderWithProviders(<ToolSetupCard modules={["sage"]} />);
    const modRow = await screen.findByTestId("setup-card-module-sage");
    expect(modRow.querySelector('[data-status="ready"]')).toBeNull();
    expect(screen.queryByTestId("setup-card-all-ready")).toBeNull();
  });

  it("offers 1-click adopt for unadopted host_matched_path restricted tools instead of falsely marking them ready", async () => {
    const adoptSpy = vi.fn();
    const backend: MockBackendState = {
      catalog: {
        managed_install_available: true,
        product_version: "1.0.0",
        wizard_completed: true,
        scenarios: [],
        modules: [],
        restricted: [
          makeRestricted({
            name: "msfragger",
            installed: false,
            host_matched_path: "/opt/proteomics/MSFragger-4.4.jar",
            host_usable: true,
          }),
        ],
      },
      tasks: [],
      profile: null,
      registryTools: [
        makeRegistryTool({
          name: "msfragger-closed",
          label: "MSFragger",
          available: false,
          state: "missing",
        }),
      ],
    };
    const baseFetch = installMockFetch(backend);
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const method = (init?.method ?? "GET").toUpperCase();
        if (method === "POST" && url.endsWith("/api/tools/restricted/msfragger/adopt")) {
          const body = init?.body ? JSON.parse(String(init.body)) : {};
          adoptSpy(body);
          backend.catalog = {
            ...backend.catalog,
            restricted: [
              makeRestricted({
                name: "msfragger",
                installed: true,
                linked: true,
                binary_path: "/opt/proteomics/MSFragger-4.4.jar",
                host_matched_path: "/opt/proteomics/MSFragger-4.4.jar",
                host_usable: true,
              }),
            ],
          };
          backend.registryTools = [
            makeRegistryTool({
              name: "msfragger-closed",
              label: "MSFragger",
              available: true,
              state: "ok",
            }),
          ];
          return jsonResponse(200, {
            ok: true,
            tool: "msfragger",
            path: "/opt/proteomics/MSFragger-4.4.jar",
            sha256: "abc",
            sha256_matched: true,
            custom_version: false,
            registered_tools: ["msfragger-closed"],
          });
        }
        return baseFetch(input, init);
      }),
    );

    renderWithProviders(<ToolSetupCard tools={["msfragger"]} />);

    const adoptBtn = await screen.findByTestId("setup-card-adopt-msfragger");
    expect(screen.queryByTestId("setup-card-all-ready")).toBeNull();
    expect(screen.queryByTestId("setup-card-continue")).toBeNull();

    fireEvent.click(adoptBtn);
    await waitFor(() => expect(adoptSpy).toHaveBeenCalledWith({ path: "/opt/proteomics/MSFragger-4.4.jar" }));
    expect(await screen.findByTestId("setup-card-all-ready")).toBeInTheDocument();
    expect(screen.getByTestId("setup-card-continue")).toBeEnabled();
  });
});
