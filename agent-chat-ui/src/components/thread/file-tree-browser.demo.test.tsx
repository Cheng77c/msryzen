import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { FileTreeBrowser } from "./file-tree-browser";
import { LangProvider } from "@/i18n";

afterEach(() => {
  cleanup();
  localStorage.removeItem("td.lang");
  vi.unstubAllGlobals();
});

it("explains when a demo directory cannot be opened", async () => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    if (String(input) === "/api/browse-default") {
      return { ok: true, json: async () => ({ path: "/w" }) };
    }
    return { ok: false, status: 403, json: async () => ({ error: "directory is not available" }) };
  }));
  render(<FileTreeBrowser mode="directory" initialPath="/w" onSelect={() => {}} onCancel={() => {}} />);
  expect(await screen.findByText("此目录不可用。请使用本次对话的工作区或开放的共享数据目录。"))
    .toBeInTheDocument();
  cleanup();
  localStorage.setItem("td.lang", "en");
  render(<LangProvider><FileTreeBrowser mode="directory" initialPath="/w" onSelect={() => {}} onCancel={() => {}} /></LangProvider>);
  expect(await screen.findByText("This folder is unavailable. Use this conversation's workspace or an available shared data folder."))
    .toBeInTheDocument();
  localStorage.removeItem("td.lang");
});

it("hides internal .studio-demo-workspaces/<uuid> segments in breadcrumbs and footer while returning real path", async () => {
  const wsRoot = "/w/.studio-demo-workspaces/84ab129f-5bb1-455a-a8b8-1ef63aa83751";
  const subPath = `${wsRoot}/uploads/batch1`;
  const listed: string[] = [];
  const onSelect = vi.fn();
  vi.stubGlobal(
    "fetch",
    vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      const path = JSON.parse(String(init?.body)).path as string;
      listed.push(path);
      return { ok: true, json: async () => ({ path, entries: [] }) };
    }),
  );

  const { container } = render(
    <FileTreeBrowser
      mode="directory"
      initialPath={subPath}
      onSelect={onSelect}
      onCancel={() => {}}
    />,
  );

  await waitFor(() => expect(listed).toEqual([subPath]));
  expect(screen.getByText("本次对话的工作区")).toBeInTheDocument();
  expect(screen.getByText("uploads")).toBeInTheDocument();
  expect(screen.getByText("batch1")).toBeInTheDocument();
  expect(screen.getByText("本次对话的工作区/uploads/batch1")).toBeInTheDocument();
  expect(container.textContent).not.toContain(".studio-demo-workspaces");
  expect(container.textContent).not.toContain("84ab129f-5bb1-455a-a8b8-1ef63aa83751");

  // Breadcrumb navigation back to session workspace root uses the real path under the hood.
  fireEvent.click(screen.getByText("本次对话的工作区"));
  await waitFor(() => expect(listed.at(-1)).toBe(wsRoot));
  expect(screen.getAllByText("本次对话的工作区").length).toBeGreaterThanOrEqual(2);
  expect(container.textContent).not.toContain(".studio-demo-workspaces");

  // Confirming selection still passes the real filesystem path.
  fireEvent.click(screen.getByRole("button", { name: "选择此文件夹" }));
  expect(onSelect).toHaveBeenCalledWith(wsRoot);

  // English UI renders matching label.
  cleanup();
  localStorage.setItem("td.lang", "en");
  const { container: enContainer } = render(
    <LangProvider>
      <FileTreeBrowser
        mode="directory"
        initialPath={subPath}
        onSelect={() => {}}
        onCancel={() => {}}
      />
    </LangProvider>,
  );
  await screen.findByText("This conversation's workspace");
  expect(screen.getByText("This conversation's workspace/uploads/batch1")).toBeInTheDocument();
  expect(enContainer.textContent).not.toContain(".studio-demo-workspaces");
  expect(enContainer.textContent).not.toContain("84ab129f-5bb1-455a-a8b8-1ef63aa83751");
});
