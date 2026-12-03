// Where "Choose a working directory" opens its folder browser: the folder
// chosen last time, else the deployment's workspace root — not the system-wide
// file-picker default, which can be a data root far from any workspace.
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { MsFilePicker } from "./ms-file-upload";
import { WorkspaceBadge } from "./workspace-badge";
import { LAST_WORKSPACE_KEY, WorkspaceGate } from "./workspace-gate";

type Call = { url: string; body?: unknown };

function stubBackend(browseDefault: { path: string; workspace: string | null }) {
  const calls: Call[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const body = init?.body ? JSON.parse(String(init.body)) : undefined;
      calls.push({ url, body });
      if (url === "/api/browse-default") {
        return { ok: true, json: async () => browseDefault } as Response;
      }
      if (url === "/api/list-dir") {
        const path = (body as { path: string }).path;
        if (path.startsWith("/gone")) {
          return { ok: false, status: 400, json: async () => ({ error: "path does not exist" }) } as Response;
        }
        return { ok: true, json: async () => ({ path, entries: [] }) } as Response;
      }
      return { ok: false, status: 404, json: async () => ({}) } as Response;
    }),
  );
  return { listed: () => calls.filter((c) => c.url === "/api/list-dir").map((c) => (c.body as { path: string }).path) };
}

describe("WorkspaceGate", () => {
  beforeEach(() => window.localStorage.clear());
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
    window.localStorage.clear();
  });

  it("opens on the deployment's workspace root", async () => {
    const backend = stubBackend({ path: "/share/data-root", workspace: "/share/ws15" });
    render(<WorkspaceGate onSelect={async () => {}} />);
    fireEvent.click(screen.getByRole("button", { name: "选择项目" }));
    await waitFor(() => expect(backend.listed()).toEqual(["/share/ws15"]));
  });

  it("prefers the folder chosen last time, and remembers a new choice", async () => {
    window.localStorage.setItem(LAST_WORKSPACE_KEY, "/share/ws15/project-a");
    const backend = stubBackend({ path: "/share/data-root", workspace: "/share/ws15" });
    const onSelect = vi.fn(async () => {});
    render(<WorkspaceGate onSelect={onSelect} />);
    fireEvent.click(screen.getByRole("button", { name: "选择项目" }));
    await waitFor(() => expect(backend.listed()).toEqual(["/share/ws15/project-a"]));

    fireEvent.click(await screen.findByRole("button", { name: "选择此文件夹" }));
    await waitFor(() => expect(onSelect).toHaveBeenCalledWith("/share/ws15/project-a"));
    await waitFor(() =>
      expect(window.localStorage.getItem(LAST_WORKSPACE_KEY)).toBe("/share/ws15/project-a"),
    );
  });

  it("falls back to the system default when the remembered folder is gone", async () => {
    window.localStorage.setItem(LAST_WORKSPACE_KEY, "/gone/project");
    const backend = stubBackend({ path: "/share/data-root", workspace: null });
    render(<WorkspaceGate onSelect={async () => {}} />);
    fireEvent.click(screen.getByRole("button", { name: "选择项目" }));
    await waitFor(() => expect(backend.listed()).toEqual(["/gone/project", "/share/data-root"]));
    expect(await screen.findByText("/share/data-root")).toBeInTheDocument();
  });

  it("the composer's workspace badge opens there too", async () => {
    const backend = stubBackend({ path: "/share/data-root", workspace: "/share/ws15" });
    render(<WorkspaceBadge workspace={null} onSelect={async () => {}} />);
    fireEvent.click(screen.getByRole("button", { name: /选择项目/ }));
    await waitFor(() => expect(backend.listed()).toEqual(["/share/ws15"]));
  });

  it("greys out WorkspaceBadge and shows locked copy after chat starts", () => {
    const backend = stubBackend({ path: "/share/data-root", workspace: "/share/ws15" });
    render(<WorkspaceBadge workspace="/share/ws15/project-a" onSelect={async () => {}} lockChange />);
    const chip = screen.getByTestId("workspace-chip");
    expect(chip).toHaveAttribute("aria-disabled", "true");
    expect(screen.getByText("会话开始后不能更换工作区")).toBeInTheDocument();
    fireEvent.click(chip);
    expect(backend.listed()).toEqual([]);
  });

  it("MsFilePicker picks directories in directory mode and registers via onAddDataRoot", async () => {
    stubBackend({ path: "/share/data-root", workspace: "/share/ws15" });
    const onAddDataRoot = vi.fn(async () => {});
    const onUploadDone = vi.fn();
    render(
      <MsFilePicker
        open
        workspacePath="/share/ws15"
        onClose={vi.fn()}
        onAddDataRoot={onAddDataRoot}
        onUploadStart={vi.fn()}
        onUploadProgress={vi.fn()}
        onUploadDone={onUploadDone}
        onUploadError={vi.fn()}
      />,
    );
    fireEvent.click(await screen.findByRole("button", { name: "选择此文件夹" }));
    await waitFor(() => expect(onAddDataRoot).toHaveBeenCalledWith(["/share/ws15"]));
    await waitFor(() => expect(onUploadDone).toHaveBeenCalled());
  });
});
