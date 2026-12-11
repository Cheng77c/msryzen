import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ToolsCatalogPanel } from "./ToolsCatalogPanel";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

function reply(status: number, body: unknown): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
    text: async () => JSON.stringify(body),
  } as Response;
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("ToolsCatalogPanel", () => {
  it("invokes onTaskSettled when a background module install task finishes", async () => {
    let taskStatus: "running" | "completed" = "running";
    const onTaskSettled = vi.fn();
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url.endsWith("/api/tools/catalog")) {
        return reply(200, {
          managed_install_available: true,
          product_version: "1.0.0",
          wizard_completed: true,
          scenarios: [],
          modules: [
            {
              name: "bottomup-open",
              version: "1.0.0",
              digest: "d1",
              size_bytes: 120_000_000,
              depends: [],
              default: false,
              installed: taskStatus === "completed",
              vendor_licenses: [],
              vendor_license_notices: {},
              tools: [],
            },
          ],
          restricted: [],
        });
      }
      if (url.endsWith("/api/tools/tasks")) {
        const current = taskStatus;
        taskStatus = "completed";
        return reply(200, {
          tasks: [
            {
              task_id: "mod-1",
              kind: "module_install",
              targets: ["bottomup-open"],
              status: current,
              stage: current === "completed" ? "done" : "downloading",
              downloaded_bytes: 120_000_000,
              total_bytes: 120_000_000,
              message: "Installing",
              error_code: null,
              next_step: null,
              official_url: null,
              license_url: null,
              result: null,
              created_at: "",
              updated_at: "",
              finished_at: current === "completed" ? "2026-12-03T00:00:00Z" : null,
            },
          ],
        });
      }
      if (method === "POST" && url.endsWith("/api/tools/modules/install")) {
        return reply(202, {
          task_id: "mod-1",
          kind: "module_install",
          targets: ["bottomup-open"],
          status: "running",
          stage: "downloading",
          downloaded_bytes: 0,
          total_bytes: 120_000_000,
          message: "Queued",
          error_code: null,
          next_step: null,
          official_url: null,
          license_url: null,
          result: null,
          created_at: "",
          updated_at: "",
          finished_at: null,
        });
      }
      return reply(404, {});
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<ToolsCatalogPanel onTaskSettled={onTaskSettled} />);
    await screen.findByTestId("tools-catalog-panel");
    expect(screen.getByTestId("catalog-module-bottomup-open")).toBeInTheDocument();

    await waitFor(() => expect(onTaskSettled).toHaveBeenCalledTimes(1), { timeout: 5000 });
  });

  it("shows a task waiting for the user from the API and wires resume and cancel to it", async () => {
    let status = "awaiting_user";
    const posts: Array<{ url: string; body: unknown }> = [];
    const task = () => ({
      task_id: "g-1",
      kind: "pack_acquire",
      targets: ["academic-a@1.0.0"],
      status,
      stage: status === "awaiting_user" ? "awaiting_user" : "cancelled",
      downloaded_bytes: 0,
      total_bytes: null,
      message: "setup.task.awaitingUser",
      error_code: null,
      next_step: null,
      official_url: null,
      license_url: null,
      result: null,
      created_at: "",
      updated_at: "",
      finished_at: null,
      awaiting_reason: "manual_download_and_license",
      awaiting_payload: {
        suites: [
          {
            suite_id: "academic-a",
            version: "1.0.0",
            source: "manual",
            download_url: "https://vendor.example.org/academic-a",
            license_url: "https://vendor.example.org/academic-a/license",
            instructions: null,
            expected_file: "academic-a-1.0.0.zip",
            expected_sha256: null,
          },
        ],
      },
    });
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if ((init?.method ?? "GET") === "POST") {
          posts.push({ url, body: init?.body ? JSON.parse(String(init.body)) : undefined });
          if (url.endsWith("/api/tools/tasks/g-1/cancel")) status = "cancelled";
          return reply(url.endsWith("/resume") ? 202 : 200, task());
        }
        if (url.endsWith("/api/tools/catalog")) {
          return reply(200, {
            managed_install_available: true,
            product_version: "1.0.0",
            wizard_completed: true,
            scenarios: [],
            modules: [],
            restricted: [],
          });
        }
        if (url.endsWith("/api/tools/tasks")) return reply(200, { tasks: [task()] });
        if (url.endsWith("/api/tools/academic-profile")) throw new Error("the profile route is gone");
        return reply(404, {});
      }),
    );

    render(<ToolsCatalogPanel />);
    const panel = await screen.findByTestId("guided-task-g-1");
    expect(screen.queryByTestId("catalog-academic-profile")).toBeNull();
    expect(panel).toHaveTextContent("academic-a-1.0.0.zip");

    fireEvent.change(screen.getByTestId("guided-path-g-1-academic-a"), { target: { value: "/opt/a/academic-a" } });
    fireEvent.click(screen.getByTestId("guided-accept-g-1"));
    fireEvent.click(screen.getByTestId("guided-resume-g-1"));
    await waitFor(() =>
      expect(posts).toContainEqual({
        url: expect.stringMatching(/\/api\/tools\/tasks\/g-1\/resume$/),
        body: { paths_by_suite: { "academic-a": "/opt/a/academic-a" }, accepted_license: true },
      }),
    );

    fireEvent.click(screen.getByTestId("guided-cancel-g-1"));
    await waitFor(() => expect(screen.queryByTestId("guided-task-g-1")).toBeNull());
    expect(posts.map((p) => p.url).some((u) => u.endsWith("/api/tools/tasks/g-1/cancel"))).toBe(true);
  });

  it("hides acquire buttons when unmanaged and constrains catalog height with collapse toggle", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/tools/catalog")) {
        return reply(200, {
          managed_install_available: false,
          product_version: null,
          wizard_completed: false,
          scenarios: [],
          modules: [],
          restricted: [
            {
              name: "msfragger",
              version: "4.4",
              acquire: "nesvilab_upgrader",
              requires: [],
              license_url: "https://msfragger.nesvilab.org/license.pdf",
              official_url: "https://msfragger.nesvilab.org/",
              download_url: null,
              register_url: null,
              endpoint: null,
              agreements: [],
              allowed_download_hosts: [],
              installed: false,
              installed_version: null,
              binary_path: null,
              linked: false,
            },
          ],
        });
      }
      if (url.endsWith("/api/tools/tasks")) return reply(200, { tasks: [] });
      return reply(404, {});
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<ToolsCatalogPanel />);
    const panel = await screen.findByTestId("tools-catalog-panel");
    expect(screen.queryByTestId("catalog-acquire-msfragger")).toBeNull();
    expect(screen.getByTestId("catalog-scan-dir")).toBeInTheDocument();

    const body = screen.getByTestId("tools-catalog-body");
    expect(body.className).toContain("overflow-y-auto");
    fireEvent.click(screen.getByTestId("catalog-toggle-collapse"));
    expect(screen.queryByTestId("tools-catalog-body")).toBeNull();
    expect(panel).toBeInTheDocument();
  });

  it("forwards onOpenModelSettings from rerun wizard to caller", async () => {
    const onOpenModels = vi.fn();
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/tools/catalog")) {
        return reply(200, {
          managed_install_available: true,
          product_version: "1.0.0",
          wizard_completed: true,
          scenarios: [],
          modules: [],
          restricted: [],
        });
      }
      if (url.endsWith("/api/tools/tasks")) return reply(200, { tasks: [] });
      return reply(404, {});
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<ToolsCatalogPanel onOpenModelSettings={onOpenModels} />);
    await screen.findByTestId("tools-catalog-panel");
    fireEvent.click(screen.getByTestId("catalog-rerun-wizard"));
    await screen.findByTestId("setup-wizard-dialog");
    fireEvent.click(screen.getByRole("button", { name: "打开模型配置" }));
    expect(onOpenModels).toHaveBeenCalledTimes(1);
    expect(screen.queryByTestId("setup-wizard-dialog")).toBeNull();
  });

  it("shows host-ready pill on satisfied_by_host modules and supports manual discovery refresh", async () => {
    let refreshCalls = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? "GET").toUpperCase();
      if (url.endsWith("/api/tools/catalog")) {
        return reply(200, {
          managed_install_available: true,
          product_version: "1.0.0",
          wizard_completed: true,
          discovery: {
            status: "ready",
            default_dirs: ["/opt"],
            custom_dirs: [],
            runtimes: [{ id: "java21", ready: true, path: "/usr/bin/java", version: "21.0.2", source: "system" }],
            open_tools: [],
            restricted_candidates: [],
          },
          scenarios: [],
          modules: [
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
          ],
          restricted: [],
        });
      }
      if (method === "POST" && url.endsWith("/api/tools/discovery/refresh")) {
        refreshCalls += 1;
        return reply(202, { status: "scanning" });
      }
      if (url.endsWith("/api/tools/tasks")) return reply(200, { tasks: [] });
      return reply(404, {});
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<ToolsCatalogPanel />);
    const modCard = await screen.findByTestId("catalog-module-java21");
    expect(modCard.querySelector('[data-status="host_ready"]')).not.toBeNull();

    fireEvent.click(screen.getByTestId("catalog-refresh-discovery"));
    await waitFor(() => expect(refreshCalls).toBe(1));
  });
});
