import { act, cleanup, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useToolSetup } from "@/hooks/use-tool-setup";
import { loadRegistry, resetToolRegistry } from "./registry";
import { resetToolSetupStore } from "./setup-store";
import type { ToolTaskSnapshot } from "./setup";

const makeTask = (overrides: Partial<ToolTaskSnapshot> = {}): ToolTaskSnapshot => ({
  task_id: "task-1",
  kind: "module_install",
  targets: ["wine"],
  status: "running",
  stage: "downloading",
  downloaded_bytes: 10,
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
  ...overrides,
});

const jsonResp = (status: number, body: unknown): Response =>
  ({ ok: status >= 200 && status < 300, status, json: async () => body }) as Response;

afterEach(() => {
  cleanup();
  resetToolSetupStore();
  resetToolRegistry();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("shared ToolSetup store (P1-1)", () => {
  it("shares submitted tasks across independent hook subscribers and keeps polling after one unmounts", async () => {
    let pollCount = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url.endsWith("/api/tools/catalog")) {
        return jsonResp(200, {
          managed_install_available: true,
          product_version: "1.0.0",
          wizard_completed: true,
          scenarios: [],
          modules: [],
          restricted: [],
        });
      }
      if (url.endsWith("/api/tools/academic-profile")) return jsonResp(200, { profile: null });
      if (method === "POST" && url.endsWith("/api/tools/modules/install")) {
        return jsonResp(202, makeTask({ task_id: "shared-1", status: "running" }));
      }
      if (url.endsWith("/api/tools/tasks")) {
        pollCount += 1;
        if (pollCount === 1) return jsonResp(200, { tasks: [] });
        return jsonResp(200, {
          tasks: [makeTask({ task_id: "shared-1", status: pollCount >= 3 ? "completed" : "running" })],
        });
      }
      return jsonResp(404, {});
    });
    vi.stubGlobal("fetch", fetchMock);

    const bannerHook = renderHook(() => useToolSetup({ enabled: true, pollMs: 40 }));
    const panelHook = renderHook(() => useToolSetup({ enabled: true, pollMs: 40 }));
    await waitFor(() => expect(bannerHook.result.current.catalogLoaded).toBe(true));

    // Panel submits a task; top banner sees it immediately via shared store.
    await act(async () => {
      await panelHook.result.current.installModules({ modules: ["wine"] });
    });
    expect(bannerHook.result.current.tasks.map((t) => t.task_id)).toEqual(["shared-1"]);

    // Unmount settings panel; banner still receives completion from the shared poll loop.
    panelHook.unmount();
    await waitFor(() => expect(bannerHook.result.current.tasks[0]?.status).toBe("completed"), {
      timeout: 2000,
    });
  });

  it("drops stale out-of-order task poll responses so cancelled tasks are never resurrected", async () => {
    let resolveSlowPoll: ((r: Response) => void) | null = null;
    let tasksCalls = 0;

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url.endsWith("/api/tools/catalog")) {
        return jsonResp(200, {
          managed_install_available: true,
          product_version: "1.0.0",
          wizard_completed: true,
          scenarios: [],
          modules: [],
          restricted: [],
        });
      }
      if (url.endsWith("/api/tools/academic-profile")) return jsonResp(200, { profile: null });
      if (url.endsWith("/api/tools/tasks")) {
        tasksCalls += 1;
        if (tasksCalls === 1) {
          return jsonResp(200, { tasks: [makeTask({ task_id: "t-race", status: "running" })] });
        }
        return new Promise<Response>((resolve) => {
          resolveSlowPoll = resolve;
        });
      }
      if (method === "POST" && url.endsWith("/api/tools/tasks/t-race/cancel")) {
        return jsonResp(200, makeTask({ task_id: "t-race", status: "cancelled", stage: "cancelled" }));
      }
      return jsonResp(404, {});
    });
    vi.stubGlobal("fetch", fetchMock);

    const { result } = renderHook(() => useToolSetup({ enabled: true, pollMs: 10_000 }));
    await waitFor(() => expect(result.current.tasks[0]?.status).toBe("running"));

    // Start an in-flight GET /tasks that will resolve slowly with stale "running".
    let slowPromise!: Promise<ToolTaskSnapshot[]>;
    act(() => {
      slowPromise = result.current.refreshTasks();
    });
    await waitFor(() => expect(resolveSlowPoll).not.toBeNull());

    // Cancel finishes first and sets status to cancelled.
    await act(async () => {
      await result.current.cancelTask("t-race");
    });
    expect(result.current.tasks[0]?.status).toBe("cancelled");

    // Now the older poll resolves with stale "running" -> must be ignored.
    await act(async () => {
      resolveSlowPoll!(jsonResp(200, { tasks: [makeTask({ task_id: "t-race", status: "running" })] }));
      await slowPromise;
    });
    expect(result.current.tasks[0]?.status).toBe("cancelled");
  });

  it("forces tool registry reload when a background task settles even without ToolManagement mounted", async () => {
    let registryLoads = 0;
    let taskReads = 0;

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/tools/catalog")) {
        return jsonResp(200, {
          managed_install_available: true,
          product_version: "1.0.0",
          wizard_completed: true,
          scenarios: [],
          modules: [],
          restricted: [],
        });
      }
      if (url.endsWith("/api/tools/academic-profile")) return jsonResp(200, { profile: null });
      if (url.endsWith("/api/tools/tasks")) {
        taskReads += 1;
        return jsonResp(200, {
          tasks: [
            makeTask({
              task_id: "t-bg",
              status: taskReads === 1 ? "running" : "completed",
              stage: taskReads === 1 ? "downloading" : "done",
            }),
          ],
        });
      }
      if (/\/api\/tools(\?|$)/.test(url)) {
        registryLoads += 1;
        return jsonResp(200, { rev: `r${registryLoads}`, tools: [], invalid: [] });
      }
      return jsonResp(404, {});
    });
    vi.stubGlobal("fetch", fetchMock);

    // Pre-populate registry cache as if workbench already loaded it for thread t1.
    await loadRegistry("t1", true);
    expect(registryLoads).toBe(1);

    const { result } = renderHook(() => useToolSetup({ enabled: true, pollMs: 30 }));
    await waitFor(() => expect(result.current.tasks[0]?.status).toBe("completed"), { timeout: 2000 });
    await waitFor(() => expect(registryLoads).toBeGreaterThanOrEqual(2), { timeout: 2000 });
  });

  it("drops stale refreshCatalog response so setWizardCompleted(true) is never reverted (R2 P2-1)", async () => {
    let resolveSlowCatalog: ((r: Response) => void) | null = null;
    let catCalls = 0;

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url.endsWith("/api/tools/catalog")) {
        catCalls += 1;
        if (catCalls === 1) {
          return jsonResp(200, {
            managed_install_available: true,
            product_version: "1.0.0",
            wizard_completed: false,
            scenarios: [],
            modules: [],
            restricted: [],
          });
        }
        return new Promise<Response>((resolve) => {
          resolveSlowCatalog = resolve;
        });
      }
      if (url.endsWith("/api/tools/tasks")) return jsonResp(200, { tasks: [] });
      if (url.endsWith("/api/tools/academic-profile")) return jsonResp(200, { profile: null });
      if (method === "PUT" && url.endsWith("/api/tools/setup-state")) {
        return jsonResp(200, { wizard_completed: true });
      }
      return jsonResp(404, {});
    });
    vi.stubGlobal("fetch", fetchMock);

    const { result } = renderHook(() => useToolSetup({ enabled: true, pollMs: 10_000 }));
    await waitFor(() => expect(result.current.catalog?.wizard_completed).toBe(false));

    let slowCat!: Promise<unknown>;
    act(() => {
      slowCat = result.current.refreshCatalog();
    });
    await waitFor(() => expect(resolveSlowCatalog).not.toBeNull());

    await act(async () => {
      await result.current.setWizardCompleted(true);
    });
    expect(result.current.catalog?.wizard_completed).toBe(true);

    await act(async () => {
      resolveSlowCatalog!(
        jsonResp(200, {
          managed_install_available: true,
          product_version: "1.0.0",
          wizard_completed: false,
          scenarios: [],
          modules: [],
          restricted: [],
        }),
      );
      await slowCat;
    });
    expect(result.current.catalog?.wizard_completed).toBe(true);
  });

  it("polls catalog while discovery.status is scanning and stops once ready without leaking timers", async () => {
    let catalogCalls = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/tools/catalog")) {
        catalogCalls += 1;
        const status = catalogCalls < 3 ? "scanning" : "ready";
        return jsonResp(200, {
          managed_install_available: true,
          product_version: "1.0.0",
          wizard_completed: false,
          discovery: {
            status,
            default_dirs: ["/opt"],
            custom_dirs: [],
            runtimes: status === "ready" ? [{ id: "java21", ready: true, path: "/usr/bin/java", version: "21.0.2", source: "system" }] : [],
            open_tools: [],
            restricted_candidates: [],
          },
          scenarios: [],
          modules: [],
          restricted: [],
        });
      }
      if (url.endsWith("/api/tools/tasks")) return jsonResp(200, { tasks: [] });
      if (url.endsWith("/api/tools/academic-profile")) return jsonResp(200, { profile: null });
      return jsonResp(404, {});
    });
    vi.stubGlobal("fetch", fetchMock);

    const { result, unmount } = renderHook(() => useToolSetup({ enabled: true, pollMs: 25 }));
    await waitFor(() => expect(result.current.catalog?.discovery?.status).toBe("ready"), { timeout: 2000 });
    expect(result.current.catalog?.discovery?.runtimes).toHaveLength(1);

    const callsAtReady = catalogCalls;
    await new Promise((r) => setTimeout(r, 90));
    expect(catalogCalls).toBe(callsAtReady);

    unmount();
  });

  it("exposes addCustomScanDir, removeCustomScanDir, and refreshDiscovery actions updating catalog", async () => {
    let customDirs: string[] = [];
    let discoveryStatus: "scanning" | "ready" = "ready";
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? "GET").toUpperCase();
      if (url.endsWith("/api/tools/catalog")) {
        return jsonResp(200, {
          managed_install_available: true,
          product_version: "1.0.0",
          wizard_completed: false,
          discovery: {
            status: discoveryStatus,
            default_dirs: ["/opt"],
            custom_dirs: [...customDirs],
            runtimes: [],
            open_tools: [],
            restricted_candidates: [],
          },
          scenarios: [],
          modules: [],
          restricted: [],
        });
      }
      if (url.endsWith("/api/tools/tasks")) return jsonResp(200, { tasks: [] });
      if (url.endsWith("/api/tools/academic-profile")) return jsonResp(200, { profile: null });
      if (method === "POST" && url.endsWith("/api/tools/scan-dirs")) {
        const body = JSON.parse(String(init?.body)) as { path: string };
        customDirs = [...customDirs, body.path];
        return jsonResp(200, {
          default_dirs: ["/opt"],
          custom_dirs: [...customDirs],
          scan: { root: body.path, candidates: [], scanned_entries: 3, truncated: false, timed_out: false },
        });
      }
      if (method === "DELETE" && url.includes("/api/tools/scan-dirs?path=")) {
        customDirs = [];
        return jsonResp(200, { default_dirs: ["/opt"], custom_dirs: [] });
      }
      if (method === "POST" && url.endsWith("/api/tools/discovery/refresh")) {
        discoveryStatus = "ready";
        return jsonResp(202, { status: "scanning" });
      }
      return jsonResp(404, {});
    });
    vi.stubGlobal("fetch", fetchMock);

    const { result } = renderHook(() => useToolSetup({ enabled: true, pollMs: 5000 }));
    await waitFor(() => expect(result.current.catalogLoaded).toBe(true));

    await act(async () => {
      await result.current.addCustomScanDir("/opt/fragpipe");
    });
    expect(result.current.catalog?.discovery?.custom_dirs).toEqual(["/opt/fragpipe"]);

    await act(async () => {
      await result.current.removeCustomScanDir("/opt/fragpipe");
    });
    expect(result.current.catalog?.discovery?.custom_dirs).toEqual([]);

    await act(async () => {
      const res = await result.current.refreshDiscovery();
      expect(res.status).toBe("scanning");
    });
  });

  it("does not overlap slow discovery catalog polls and settles to ready without livelock", async () => {
    let catalogCalls = 0;
    let resolveSlowReady: ((r: Response) => void) | null = null;

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/tools/catalog")) {
        catalogCalls += 1;
        if (catalogCalls === 1) {
          return jsonResp(200, {
            managed_install_available: true,
            product_version: "1.0.0",
            wizard_completed: false,
            discovery: {
              status: "scanning",
              default_dirs: ["/opt"],
              custom_dirs: [],
              runtimes: [],
              open_tools: [],
              restricted_candidates: [],
            },
            scenarios: [],
            modules: [],
            restricted: [],
          });
        }
        return new Promise<Response>((resolve) => {
          resolveSlowReady = resolve;
        });
      }
      if (url.endsWith("/api/tools/tasks")) return jsonResp(200, { tasks: [] });
      if (url.endsWith("/api/tools/academic-profile")) return jsonResp(200, { profile: null });
      return jsonResp(404, {});
    });
    vi.stubGlobal("fetch", fetchMock);

    const { result, unmount } = renderHook(() => useToolSetup({ enabled: true, pollMs: 20 }));
    await waitFor(() => expect(resolveSlowReady).not.toBeNull(), { timeout: 2000 });

    // Wait across multiple poll intervals while the second catalog request is still in flight.
    await new Promise((r) => setTimeout(r, 90));
    expect(catalogCalls).toBe(2);

    await act(async () => {
      resolveSlowReady!(
        jsonResp(200, {
          managed_install_available: true,
          product_version: "1.0.0",
          wizard_completed: false,
          discovery: {
            status: "ready",
            default_dirs: ["/opt"],
            custom_dirs: [],
            runtimes: [{ id: "java21", ready: true, path: "/usr/bin/java", version: "21.0.2", source: "system" }],
            open_tools: [],
            restricted_candidates: [],
          },
          scenarios: [],
          modules: [],
          restricted: [],
        }),
      );
    });

    await waitFor(() => expect(result.current.catalog?.discovery?.status).toBe("ready"));
    expect(catalogCalls).toBe(2);
    unmount();
  });

  it("halts discovery polling after consecutive 503 errors instead of hammering the backend forever", async () => {
    let catalogCalls = 0;

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/tools/catalog")) {
        catalogCalls += 1;
        if (catalogCalls === 1) {
          return jsonResp(200, {
            managed_install_available: true,
            product_version: "1.0.0",
            wizard_completed: false,
            discovery: {
              status: "scanning",
              default_dirs: ["/opt"],
              custom_dirs: [],
              runtimes: [],
              open_tools: [],
              restricted_candidates: [],
            },
            scenarios: [],
            modules: [],
            restricted: [],
          });
        }
        return jsonResp(503, { error_code: "CATALOG_UNAVAILABLE", message: "Service unavailable" });
      }
      if (url.endsWith("/api/tools/tasks")) return jsonResp(200, { tasks: [] });
      if (url.endsWith("/api/tools/academic-profile")) return jsonResp(200, { profile: null });
      return jsonResp(404, {});
    });
    vi.stubGlobal("fetch", fetchMock);

    const { unmount } = renderHook(() => useToolSetup({ enabled: true, pollMs: 15 }));
    // 1 initial load + 3 consecutive failed discovery polls = 4 total calls, then halted.
    await waitFor(() => expect(catalogCalls).toBeGreaterThanOrEqual(4), { timeout: 2000 });
    await new Promise((r) => setTimeout(r, 90));
    expect(catalogCalls).toBe(4);
    unmount();
  });

  it("refreshes catalog and forces registry reload after adoptRestricted and adoptDetectedRestricted, and refreshes profile on batch codes", async () => {
    let catalogCalls = 0;
    let registryCalls = 0;
    let profileSaved = false;

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? "GET").toUpperCase();
      if (url.endsWith("/api/tools/catalog")) {
        catalogCalls += 1;
        return jsonResp(200, {
          managed_install_available: true,
          product_version: "1.0.0",
          wizard_completed: false,
          scenarios: [],
          modules: [],
          restricted: [],
        });
      }
      if (url.endsWith("/api/tools/tasks")) return jsonResp(200, { tasks: [] });
      if (url.endsWith("/api/tools/academic-profile")) {
        return jsonResp(200, {
          profile: profileSaved
            ? { first_name: "Ada", last_name: "Lovelace", email: "ada@example.org", institution: "Lab" }
            : null,
        });
      }
      if (/\/api\/tools(\?|$)/.test(url)) {
        registryCalls += 1;
        return jsonResp(200, { rev: `r${registryCalls}`, tools: [], invalid: [] });
      }
      if (method === "POST" && url.endsWith("/api/tools/restricted/msfragger/adopt")) {
        return jsonResp(200, {
          ok: true,
          tool: "msfragger",
          path: "/opt/MSFragger-4.4.jar",
          sha256: "abc",
          sha256_matched: true,
          custom_version: false,
          registered_tools: ["msfragger-closed"],
        });
      }
      if (method === "POST" && url.endsWith("/api/tools/restricted/adopt-detected")) {
        return jsonResp(200, {
          ok: true,
          adopted: [{ tool: "msfragger", path: "/opt/MSFragger-4.4.jar", registered_tools: ["msfragger-closed"] }],
          skipped: [],
        });
      }
      if (method === "POST" && url.endsWith("/api/tools/restricted/nesvilab/request-codes")) {
        profileSaved = true;
        return jsonResp(200, {
          ok: true,
          email: "ada@example.org",
          results: [{ tool: "msfragger", ok: true, message: "Sent" }],
        });
      }
      return jsonResp(404, {});
    });
    vi.stubGlobal("fetch", fetchMock);

    await loadRegistry("t-adopt", true);
    expect(registryCalls).toBe(1);

    const { result } = renderHook(() => useToolSetup({ enabled: true, pollMs: 10_000 }));
    await waitFor(() => expect(result.current.catalogLoaded).toBe(true));
    const catBefore = catalogCalls;

    await act(async () => {
      const res = await result.current.adoptRestricted("msfragger", { path: "/opt/MSFragger-4.4.jar" });
      expect(res.ok).toBe(true);
    });
    expect(catalogCalls).toBeGreaterThan(catBefore);
    await waitFor(() => expect(registryCalls).toBeGreaterThanOrEqual(2));

    const regBeforeDetected = registryCalls;
    await act(async () => {
      const res = await result.current.adoptDetectedRestricted();
      expect(res.adopted).toHaveLength(1);
    });
    await waitFor(() => expect(registryCalls).toBeGreaterThan(regBeforeDetected));

    await act(async () => {
      const res = await result.current.requestNesvilabBatchCodes({
        tools: ["msfragger"],
        profile: { first_name: "Ada", last_name: "Lovelace", email: "ada@example.org", institution: "Lab" },
        accepted_agreements: { msfragger: ["academic"] },
        save_profile: true,
      });
      expect(res.ok).toBe(true);
    });
    await waitFor(() => expect(result.current.academicProfile?.email).toBe("ada@example.org"));
  });
});
