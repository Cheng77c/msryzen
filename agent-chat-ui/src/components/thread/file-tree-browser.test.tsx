// The picker is portal-mounted to <body>, so it only shows above the
// workbench's fullscreen shell (position: fixed; z-index in base-panel.css) if
// its own z-index is higher. Data is now picked from a step's inspector, which
// is open in fullscreen too — the browser suite used to leave fullscreen first
// because the modal rendered behind the canvas.
import { readFileSync } from "node:fs";
import path from "node:path";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";

import { FileTreeBrowser } from "./file-tree-browser";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

/** The number in a Tailwind `z-50` / `z-[10000]` class. */
function zIndexClass(className: string): number {
  const m = /(?:^|\s)z-(?:\[(\d+)\]|(\d+))(?=\s|$)/.exec(className);
  return m ? Number(m[1] ?? m[2]) : Number.NaN;
}

it("stacks above the workbench's fullscreen shell", () => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => ({ ok: true, json: async () => ({ path: "/data", entries: [] }) })),
  );
  render(<FileTreeBrowser mode="file" onSelect={() => {}} onCancel={() => {}} />);

  const overlay = document.body.querySelector<HTMLElement>(".fixed.inset-0");
  expect(overlay).not.toBeNull();

  // Under jsdom import.meta.url is no file: URL; __dirname does not depend on cwd.
  const css = readFileSync(
    path.resolve(__dirname, "panels/base/base-panel.css"),
    "utf8",
  );
  const shell = /\.bu-shell--fullscreen\s*\{[^}]*z-index:\s*(\d+)/.exec(css);
  expect(shell).not.toBeNull();

  expect(zIndexClass(overlay!.className)).toBeGreaterThan(Number(shell![1]));
});

const FOLDER = [
  { name: "sub", is_dir: true },
  { name: "day30a_1.mzML", is_dir: false },
  { name: "day30a_2.mzML", is_dir: false },
  { name: "db.fasta", is_dir: false },
  { name: "notes.txt", is_dir: false },
];

/** /api/list-dir answers every path with FOLDER's entries. */
function stubFolder() {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => ({
      ok: true,
      json: async () => ({ path: JSON.parse(String(init?.body)).path, entries: FOLDER }),
    })),
  );
}

it("ticks every file of one type in a folder and confirms them together", async () => {
  stubFolder();
  const onSelectMany = vi.fn();
  render(
    <FileTreeBrowser
      mode="file"
      multiple
      onSelectMany={onSelectMany}
      onCancel={() => {}}
      initialPath="/share/lyc/MSRyzen-Data"
    />,
  );
  await screen.findByText("day30a_1.mzML");

  fireEvent.change(screen.getByLabelText("文件类型"), { target: { value: ".mzml" } });
  // Other types are greyed out; folders stay navigable.
  expect(screen.getByRole("button", { name: "db.fasta" })).toBeDisabled();
  expect(screen.getByRole("button", { name: "sub" })).toBeEnabled();

  fireEvent.click(screen.getByRole("button", { name: "全选（2）" }));
  fireEvent.click(screen.getByRole("button", { name: "选择 2 个文件" }));
  expect(onSelectMany).toHaveBeenCalledWith([
    "/share/lyc/MSRyzen-Data/day30a_1.mzML",
    "/share/lyc/MSRyzen-Data/day30a_2.mzML",
  ]);
});

it("toggles files one by one across types", async () => {
  stubFolder();
  const onSelectMany = vi.fn();
  render(
    <FileTreeBrowser mode="file" multiple onSelectMany={onSelectMany} onCancel={() => {}} initialPath="/d" />,
  );
  const fasta = await screen.findByRole("button", { name: "db.fasta" });
  const run = screen.getByRole("button", { name: "day30a_2.mzML" });
  fireEvent.click(fasta);
  fireEvent.click(run);
  fireEvent.click(fasta);
  expect(run).toHaveAttribute("aria-pressed", "true");
  expect(fasta).toHaveAttribute("aria-pressed", "false");

  fireEvent.click(screen.getByRole("button", { name: "选择 1 个文件" }));
  await waitFor(() => expect(onSelectMany).toHaveBeenCalledWith(["/d/day30a_2.mzML"]));
});

// A double-click is carried by two clicks that fire before `dblclick` does.
// Multi-selecting, those two clicks tick and untick the row, so the gesture
// used to end where it started — nothing selected, no feedback, while the
// same gesture in a single-pick slot confirms and closes. `userEvent` is used
// over `fireEvent.doubleClick` precisely because it dispatches that real
// click-click-dblclick sequence.
it("keeps a file ticked when it is double-clicked in multi-select mode", async () => {
  stubFolder();
  render(
    <FileTreeBrowser mode="file" multiple onSelectMany={() => {}} onCancel={() => {}} initialPath="/d" />,
  );
  const run = await screen.findByRole("button", { name: "day30a_1.mzML" });
  const user = userEvent.setup();

  await user.dblClick(run);
  expect(run).toHaveAttribute("aria-pressed", "true");
  expect(screen.getByRole("button", { name: "选择 1 个文件" })).toBeEnabled();

  // Double-clicking a row that is already ticked must not undo it either —
  // that is the case a plain toggle in the `dblclick` handler gets wrong.
  await user.dblClick(run);
  expect(run).toHaveAttribute("aria-pressed", "true");
});

it("still confirms and closes on a double-click in single-select mode", async () => {
  stubFolder();
  const onSelect = vi.fn();
  render(
    <FileTreeBrowser mode="file" onSelect={onSelect} onCancel={() => {}} initialPath="/d" />,
  );
  const run = await screen.findByRole("button", { name: "day30a_1.mzML" });

  await userEvent.setup().dblClick(run);
  expect(onSelect).toHaveBeenCalledTimes(1);
  expect(onSelect).toHaveBeenCalledWith("/d/day30a_1.mzML");
});

// P3-D3 / X18：dirExts 里的目录（Bruker .d）是一个数据单元——像文件一样勾选，不进入。
const WITH_D = [
  { name: "runA.d", is_dir: true },
  { name: "runB.D", is_dir: true },
  { name: "sub", is_dir: true },
  { name: "x.mzML", is_dir: false },
];

function stubWithD() {
  const fetchMock = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => ({
    ok: true,
    json: async () => ({ path: JSON.parse(String(init?.body)).path, entries: WITH_D }),
  }));
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

it("dirExts: a .d directory is ticked, not opened, and comes back as one path", async () => {
  const fetchMock = stubWithD();
  const user = userEvent.setup();
  const onSelectMany = vi.fn();
  render(
    <FileTreeBrowser
      mode="file"
      multiple
      dirExts={[".d"]}
      onSelectMany={onSelectMany}
      onCancel={() => {}}
      initialPath="/data"
    />,
  );
  await user.click(await screen.findByText("runA.d"));
  await user.click(screen.getByText("runB.D"));
  const lists = () => fetchMock.mock.calls.length;
  const before = lists();
  expect(screen.getAllByText("数据目录").length).toBe(2);
  await user.click(screen.getByRole("button", { name: /选择 2 个文件/ }));
  expect(onSelectMany).toHaveBeenCalledWith(["/data/runA.d", "/data/runB.D"]);
  expect(lists()).toBe(before); // 勾选不触发任何目录列举
});

it("dirExts: an ordinary folder is still opened, and without dirExts a .d is a folder", async () => {
  const fetchMock = stubWithD();
  const user = userEvent.setup();
  const { unmount } = render(
    <FileTreeBrowser mode="file" multiple dirExts={[".d"]} onSelectMany={() => {}} onCancel={() => {}} initialPath="/data" />,
  );
  await user.click(await screen.findByText("sub"));
  await waitFor(() =>
    expect(fetchMock.mock.calls.some((c) => JSON.parse(String(c[1]?.body)).path === "/data/sub")).toBe(true),
  );
  unmount();
  fetchMock.mockClear();
  render(<FileTreeBrowser mode="file" multiple onSelectMany={() => {}} onCancel={() => {}} initialPath="/data" />);
  await user.click(await screen.findByText("runA.d"));
  await waitFor(() =>
    expect(fetchMock.mock.calls.some((c) => JSON.parse(String(c[1]?.body)).path === "/data/runA.d")).toBe(true),
  );
});

it.each([
  ["C:\\Users\\14175\\OneDrive\\文档\\Topdown", ["C:\\", "C:\\Users", "C:\\Users\\14175", "C:\\Users\\14175\\OneDrive", "C:\\Users\\14175\\OneDrive\\文档"]],
  ["\\\\srv\\share\\a\\b", ["\\\\srv\\share\\", "\\\\srv\\share\\a"]],
  ["/data/x/y", ["/data", "/data/x"]],
])("breadcrumb clicks on %s open native parent paths", async (start, parents) => {
  const listed: string[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      const path = JSON.parse(String(init?.body)).path as string;
      listed.push(path);
      return { ok: true, json: async () => ({ path, entries: [] }) };
    }),
  );
  render(<FileTreeBrowser mode="directory" onSelect={() => {}} onCancel={() => {}} initialPath={start} />);
  await waitFor(() => expect(listed).toEqual([start]));
  // Each click shortens the trail, so walk up from the nearest parent.
  for (const p of [...parents].reverse()) {
    fireEvent.click(screen.getByTitle(p));
    await waitFor(() => expect(listed.at(-1)).toBe(p));
  }
});
