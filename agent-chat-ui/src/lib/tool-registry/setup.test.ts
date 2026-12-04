import { afterEach, describe, expect, it, vi } from "vitest";

import {
  ToolSetupError,
  acquireRestrictedTool,
  addCustomScanDir,
  cancelToolTask,
  collectVendorLicenses,
  computeSelectedModuleBytes,
  fetchAcademicProfile,
  fetchScanDirs,
  fetchSetupState,
  fetchToolTask,
  fetchToolTasks,
  fetchToolsCatalog,
  formatBytes,
  installToolModules,
  isSafeHttpUrl,
  refreshDiscovery,
  removeCustomScanDir,
  saveAcademicProfile,
  saveSetupState,
  scanToolsDirectory,
  waitForToolTaskTerminal,
  type CatalogModuleSpec,
} from "./setup";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

const reply = (status: number, body: unknown = {}) =>
  vi.fn(
    async (_u: string, _i?: RequestInit) =>
      ({ ok: status >= 200 && status < 300, status, json: async () => body }) as Response,
  );

describe("tool-setup API client", () => {
  it("fetches catalog, tasks, profile, and setup state and degrades gracefully on 404 or empty payload", async () => {
    vi.stubGlobal("fetch", reply(404));
    expect(await fetchToolsCatalog()).toBeNull();
    expect(await fetchToolTasks()).toEqual([]);
    expect(await fetchAcademicProfile()).toBeNull();
    expect(await fetchSetupState()).toBeNull();

    vi.stubGlobal("fetch", reply(200, {}));
    expect(await fetchToolsCatalog()).toBeNull();
  });

  it("calls all M2 endpoints with exact paths, methods, and payloads", async () => {
    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (method === "GET" && url.endsWith("/api/tools/catalog")) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            managed_install_available: true,
            product_version: "1.0.0",
            wizard_completed: false,
            scenarios: [],
            modules: [],
            restricted: [],
          }),
        } as Response;
      }
      if (method === "POST" && url.endsWith("/api/tools/modules/install")) {
        return {
          ok: true,
          status: 202,
          json: async () => ({ task_id: "t-mod", kind: "module_install", targets: ["wine"], status: "queued", stage: "queued" }),
        } as Response;
      }
      if (method === "POST" && url.endsWith("/api/tools/restricted/msfragger/acquire")) {
        return {
          ok: true,
          status: 200,
          json: async () => ({ ok: true, email_sent: true, tool: "msfragger", email: "ada@example.org", message: "Sent" }),
        } as Response;
      }
      if (method === "POST" && url.endsWith("/api/tools/scan-dir")) {
        return {
          ok: true,
          status: 200,
          json: async () => ({ root: "/opt", candidates: [], scanned_entries: 12, truncated: false, timed_out: false }),
        } as Response;
      }
      if (method === "GET" && url.endsWith("/api/tools/tasks")) {
        return { ok: true, status: 200, json: async () => ({ tasks: [{ task_id: "t-mod" }] }) } as Response;
      }
      if (method === "GET" && url.endsWith("/api/tools/tasks/t-mod")) {
        return { ok: true, status: 200, json: async () => ({ task_id: "t-mod", status: "running" }) } as Response;
      }
      if (method === "POST" && url.endsWith("/api/tools/tasks/t-mod/cancel")) {
        return { ok: true, status: 200, json: async () => ({ task_id: "t-mod", status: "cancelled" }) } as Response;
      }
      if (method === "PUT" && url.endsWith("/api/tools/academic-profile")) {
        const parsed = JSON.parse(String(init?.body));
        return { ok: true, status: 200, json: async () => ({ profile: parsed }) } as Response;
      }
      if (method === "PUT" && url.endsWith("/api/tools/setup-state")) {
        const parsed = JSON.parse(String(init?.body));
        return { ok: true, status: 200, json: async () => parsed } as Response;
      }
      return { ok: false, status: 404, json: async () => ({}) } as Response;
    });
    vi.stubGlobal("fetch", mockFetch);

    const cat = await fetchToolsCatalog();
    expect(cat?.managed_install_available).toBe(true);

    const task = await installToolModules({ modules: ["wine"], accepted_vendor_licenses: ["thermo"] });
    expect(task.task_id).toBe("t-mod");

    const codeRes = await acquireRestrictedTool("msfragger", {
      mode: "nesvilab_upgrader",
      action: "request_code",
      accepted_agreements: ["academic"],
      profile: { first_name: "Ada", last_name: "Lovelace", email: "ada@example.org", institution: "Lab" },
      save_profile: true,
    });
    expect("email_sent" in codeRes && codeRes.email_sent).toBe(true);

    const scan = await scanToolsDirectory({ path: "/opt" });
    expect(scan.scanned_entries).toBe(12);

    expect(await fetchToolTasks()).toHaveLength(1);
    expect((await fetchToolTask("t-mod")).status).toBe("running");
    expect((await cancelToolTask("t-mod")).status).toBe("cancelled");

    const prof = await saveAcademicProfile({
      first_name: "Ada",
      last_name: "Lovelace",
      email: "ada@example.org",
      institution: "Lab",
    });
    expect(prof.email).toBe("ada@example.org");

    const state = await saveSetupState(true);
    expect(state.wizard_completed).toBe(true);
  });

  it("parses structured ToolSetupError fields including official_url and next_step", async () => {
    vi.stubGlobal(
      "fetch",
      reply(422, {
        ok: false,
        error_code: "AGREEMENTS_NOT_ACCEPTED",
        message: "Agreements required",
        next_step: "Check every required license agreement.",
        official_url: "https://msfragger.nesvilab.org/",
        license_url: "https://msfragger.nesvilab.org/license.pdf",
        missing_agreements: ["academic"],
      }),
    );

    const err = await acquireRestrictedTool("msfragger", { mode: "nesvilab_upgrader", action: "request_code" }).catch(
      (e) => e,
    );
    expect(err).toBeInstanceOf(ToolSetupError);
    expect(err.kind).toBe("refused");
    expect(err.status).toBe(422);
    expect(err.errorCode).toBe("AGREEMENTS_NOT_ACCEPTED");
    expect(err.nextStep).toBe("Check every required license agreement.");
    expect(err.officialUrl).toBe("https://msfragger.nesvilab.org/");
    expect(err.missingAgreements).toEqual(["academic"]);
  });

  it("times out stalled requests as ToolSetupError(timeout)", async () => {
    vi.useFakeTimers();
    vi.stubGlobal(
      "fetch",
      vi.fn((_u: unknown, init?: RequestInit) =>
        new Promise((_res, rej) => {
          init?.signal?.addEventListener("abort", () => rej(new DOMException("aborted", "AbortError")));
        }),
      ),
    );
    const p = saveSetupState(true).catch((e) => e);
    await vi.advanceTimersByTimeAsync(20_000);
    const err = await p;
    expect(err).toBeInstanceOf(ToolSetupError);
    expect(err.kind).toBe("timeout");
  });

  it("resolves transitive vendor licenses, uninstalled bytes, byte formatting, and URL safety", () => {
    const modules: CatalogModuleSpec[] = [
      {
        name: "wine",
        version: "9.0",
        digest: "a",
        size_bytes: 100_000_000,
        depends: [],
        default: true,
        installed: true,
        vendor_licenses: ["thermo"],
        vendor_license_notices: { thermo: { summary: "Thermo RawFileReader", copyright: "Copyright Thermo" } },
        tools: [],
      },
      {
        name: "topdown",
        version: "1.0",
        digest: "b",
        size_bytes: 50_000_000,
        depends: ["wine"],
        default: true,
        installed: false,
        vendor_licenses: ["bruker"],
        vendor_license_notices: { bruker: { summary: "Bruker SDK", copyright: "Copyright Bruker" } },
        tools: [],
      },
    ];

    const notices = collectVendorLicenses(modules, ["topdown"]);
    expect(notices.map((n) => n.id)).toEqual(["bruker", "thermo"]);
    expect(computeSelectedModuleBytes(modules, ["topdown"])).toBe(50_000_000);
    expect(formatBytes(0)).toBe("0 B");
    expect(formatBytes(1024 * 1024 * 25)).toBe("25.0 MB");
    expect(isSafeHttpUrl("https://example.org/license.pdf")).toBe(true);
    expect(isSafeHttpUrl("javascript:alert(1)")).toBe(false);
    expect(isSafeHttpUrl(null)).toBe(false);
  });

  it("aborts waitForToolTaskTerminal immediately when AbortSignal fires without leaking timers (R2 P1-2)", async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn(async () => ({
      ok: true,
      status: 200,
      json: async () => ({ task_id: "t-poll", status: "running", stage: "downloading" }),
    }) as Response);
    vi.stubGlobal("fetch", fetchMock);

    const ctl = new AbortController();
    const p = waitForToolTaskTerminal("t-poll", 5000, 60_000, ctl.signal).catch((e) => e);
    await vi.advanceTimersByTimeAsync(10);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    ctl.abort();
    const err = await p;
    expect(err).toBeInstanceOf(DOMException);
    expect(err.name).toBe("AbortError");

    await vi.advanceTimersByTimeAsync(10_000);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("calls scan-dirs CRUD and discovery refresh endpoints with exact HTTP contracts", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? "GET").toUpperCase();
      if (method === "GET" && url.endsWith("/api/tools/scan-dirs")) {
        return {
          ok: true,
          status: 200,
          json: async () => ({ default_dirs: ["/opt"], custom_dirs: ["/opt/lab"] }),
        } as Response;
      }
      if (method === "POST" && url.endsWith("/api/tools/scan-dirs")) {
        const parsed = JSON.parse(String(init?.body)) as { path: string };
        return {
          ok: true,
          status: 200,
          json: async () => ({
            default_dirs: ["/opt"],
            custom_dirs: ["/opt/lab", parsed.path],
            scan: {
              root: parsed.path,
              candidates: [],
              scanned_entries: 4,
              truncated: false,
              timed_out: false,
            },
          }),
        } as Response;
      }
      if (method === "DELETE" && url.includes("/api/tools/scan-dirs?path=%2Fopt%2Flab%20tools")) {
        return {
          ok: true,
          status: 200,
          json: async () => ({ default_dirs: ["/opt"], custom_dirs: [] }),
        } as Response;
      }
      if (method === "POST" && url.endsWith("/api/tools/discovery/refresh")) {
        return {
          ok: true,
          status: 202,
          json: async () => ({ status: "scanning" }),
        } as Response;
      }
      return { ok: false, status: 404, json: async () => ({}) } as Response;
    });
    vi.stubGlobal("fetch", fetchMock);

    const dirs = await fetchScanDirs();
    expect(dirs).toEqual({ default_dirs: ["/opt"], custom_dirs: ["/opt/lab"] });

    const added = await addCustomScanDir("/opt/lab tools");
    expect(added.custom_dirs).toEqual(["/opt/lab", "/opt/lab tools"]);
    expect(added.scan.scanned_entries).toBe(4);

    const removed = await removeCustomScanDir("/opt/lab tools");
    expect(removed.custom_dirs).toEqual([]);

    const refreshed = await refreshDiscovery();
    expect(refreshed).toEqual({ status: "scanning" });

    vi.stubGlobal("fetch", reply(404));
    expect(await fetchScanDirs()).toBeNull();
  });

  it("skips modules marked satisfied_by_host when computing selected download bytes", () => {
    const modules: CatalogModuleSpec[] = [
      {
        name: "java21",
        version: "21.0",
        digest: "j1",
        size_bytes: 180_000_000,
        depends: [],
        default: false,
        installed: false,
        satisfied_by_host: true,
        host_tools_found: ["java21"],
        missing_tools: [],
        vendor_licenses: [],
        vendor_license_notices: {},
        tools: [],
      },
      {
        name: "fragpipe-open",
        version: "1.0",
        digest: "f1",
        size_bytes: 60_000_000,
        depends: ["java21"],
        default: false,
        installed: false,
        satisfied_by_host: false,
        host_tools_found: [],
        missing_tools: ["philosopher"],
        vendor_licenses: [],
        vendor_license_notices: {},
        tools: [{ name: "philosopher", version: "5.1", license: "Apache-2.0" }],
      },
    ];
    expect(computeSelectedModuleBytes(modules, ["fragpipe-open"])).toBe(60_000_000);
    expect(computeSelectedModuleBytes(modules, ["java21"])).toBe(0);
  });
});
