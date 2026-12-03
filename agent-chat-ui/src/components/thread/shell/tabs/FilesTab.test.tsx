// 文件标签页（设计稿 §4）：落在线程工作区根、目录原地展开（树）、表格预览、
// 「在对话中引用」把绝对路径塞进输入框、二进制给提示而不是报错。
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { LANG_STORAGE_KEY, LangProvider } from "@/i18n";
import type { DockTabProps } from "../dock-types";
import { FilesTab } from "./FilesTab";

const WS = "/ws/thread-1";

const DIRS: Record<string, { name: string; is_dir: boolean; size?: number }[]> =
  {
    [WS]: [
      { name: "results", is_dir: true },
      { name: "notes.md", is_dir: false, size: 12 },
      { name: "runs", is_dir: true },
    ],
    [`${WS}/runs`]: [
      { name: "hek_C04.d", is_dir: true },
      { name: "small.mzML", is_dir: false, size: 5 },
    ],
    [`${WS}/results`]: [
      { name: "psm.tsv", is_dir: false, size: 2048 },
      { name: "summary.json", is_dir: false, size: 30 },
      { name: "broken.json", is_dir: false, size: 10 },
    ],
    "/data/project_raw": [
      { name: "ids.tsv", is_dir: false, size: 40 },
      { name: "run_A.d", is_dir: true },
    ],
  };

const FILES: Record<string, { status: number; body: unknown }> = {
  [`${WS}/results/psm.tsv`]: {
    status: 200,
    body: {
      ok: true,
      path: `${WS}/results/psm.tsv`,
      bytes: 2048,
      truncated: false,
      text: "peptide\tqvalue\nPEPTIDEK\t0.001\nSAMPLER\t0.004",
    },
  },
  [`${WS}/results/summary.json`]: {
    status: 200,
    body: {
      ok: true,
      path: `${WS}/results/summary.json`,
      bytes: 30,
      truncated: false,
      text: '{"counts": {"psm": 71448}, "ok": true}',
    },
  },
  [`${WS}/results/broken.json`]: {
    status: 200,
    body: {
      ok: true,
      path: `${WS}/results/broken.json`,
      bytes: 10,
      truncated: true,
      text: '{"a": [1, 2,',
    },
  },
  "/data/project_raw/ids.tsv": {
    status: 200,
    body: {
      ok: true,
      path: "/data/project_raw/ids.tsv",
      bytes: 40,
      truncated: false,
      text: "peptide\tscan\nOUTSIDEK\t12",
    },
  },
  "/elsewhere/secret.txt": {
    status: 403,
    body: { ok: false, error: "path is outside this thread's workspace" },
  },
  [`${WS}/blob.pepindex`]: {
    status: 415,
    body: { ok: false, error: "binary file — no preview available" },
  },
};

function reply(status: number, body: unknown): Response {
  return { ok: status >= 200 && status < 300, status, json: async () => body } as Response;
}

// Some cases make the data-directory request slow or fail.
let threadHandler: (() => Promise<Response>) | null = null;

function stubBackend() {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/list-dir") {
        const { path, stat } = JSON.parse(String(init!.body)) as {
          path: string;
          stat?: boolean;
        };
        // 「文件」标签页是唯一要 stat 的调用点。
        expect(stat).toBe(true);
        return reply(200, { path, entries: DIRS[path] ?? [] });
      }
      if (url.startsWith("/api/workspace-file")) {
        const path = new URL(url, "http://x").searchParams.get("path") ?? "";
        const hit = FILES[path];
        return hit ? reply(hit.status, hit.body) : reply(404, { ok: false });
      }
      if (url.endsWith(`/threads/thread-1`)) {
        if (threadHandler) return threadHandler();
        return reply(200, { data_roots: ["/data/project_raw"] });
      }
      return reply(404, {});
    }),
  );
}

function renderTab(over: Partial<DockTabProps> = {}) {
  const setParams = vi.fn();
  const insertIntoComposer = vi.fn();
  const props: DockTabProps = {
    threadId: "thread-1",
    workspace: WS,
    active: true,
    params: {},
    setParams,
    requestFocus: vi.fn(),
    insertIntoComposer,
    closeDock: vi.fn(),
    ...over,
  };
  render(<FilesTab {...props} />);
  return { setParams, insertIntoComposer };
}

afterEach(() => {
  threadHandler = null;
  window.localStorage.clear();
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("FilesTab", () => {
  it("落在线程工作区根，列出目录与文件（带大小）", async () => {
    stubBackend();
    renderTab();
    expect(await screen.findByText("results")).toBeInTheDocument();
    expect(screen.getByText("notes.md")).toBeInTheDocument();
    expect(screen.getByText("12 B")).toBeInTheDocument();
  });

  // 以前是「点进去再返回」的导航式：点目录整列换成下一层。现在是原地展开的树，
  // 所以断言改成「同级的 notes.md 还在、目录标成已展开」，深链参数的断言不变。
  it("点目录原地展开，选文件把路径写进深链参数", async () => {
    stubBackend();
    const user = userEvent.setup();
    const { setParams } = renderTab();
    await user.click(await screen.findByText("results"));
    await user.click(await screen.findByText("psm.tsv"));
    expect(setParams).toHaveBeenCalledWith({ path: `${WS}/results/psm.tsv` });
    expect(screen.getByText("notes.md")).toBeInTheDocument();
    expect(
      screen.getByRole("treeitem", { name: /results/ }),
    ).toHaveAttribute("aria-expanded", "true");

    // 再点一次收起，子项消失。
    await user.click(screen.getByText("results"));
    expect(screen.queryByText("psm.tsv")).toBeNull();
  });

  it("深链指到子目录里的文件：自动展开上级目录并标成选中", async () => {
    stubBackend();
    renderTab({ params: { path: `${WS}/results/psm.tsv` } });
    const item = await screen.findByRole("treeitem", { name: /psm\.tsv/ });
    expect(item).toHaveAttribute("aria-selected", "true");
    expect(item).toHaveAttribute("aria-level", "2");
  });

  it("键盘：↓ 移动、→ 展开、Enter 预览、← 回到上级", async () => {
    stubBackend();
    const { setParams } = renderTab();
    const results = await screen.findByRole("treeitem", { name: /results/ });
    results.focus();
    fireEvent.keyDown(results, { key: "ArrowRight" });
    const psm = await screen.findByRole("treeitem", { name: /psm\.tsv/ });
    fireEvent.keyDown(results, { key: "ArrowRight" });
    expect(psm).toHaveFocus();
    fireEvent.keyDown(psm, { key: "Enter" });
    expect(setParams).toHaveBeenCalledWith({ path: `${WS}/results/psm.tsv` });
    fireEvent.keyDown(psm, { key: "ArrowLeft" });
    expect(results).toHaveFocus();
    fireEvent.keyDown(results, { key: "ArrowLeft" });
    expect(results).toHaveAttribute("aria-expanded", "false");
    fireEvent.keyDown(results, { key: "ArrowDown" });
    expect(screen.getByRole("treeitem", { name: /notes\.md/ })).toHaveFocus();
  });

  it("展开状态按工作区记在本机，重新挂载后恢复", async () => {
    stubBackend();
    const user = userEvent.setup();
    renderTab();
    await user.click(await screen.findByText("results"));
    expect(await screen.findByText("psm.tsv")).toBeInTheDocument();
    cleanup();
    renderTab();
    expect(await screen.findByText("psm.tsv")).toBeInTheDocument();
  });

  it("按文件名筛选：只在已加载的节点里找，命中的行连同上级目录一起显示", async () => {
    stubBackend();
    const user = userEvent.setup();
    renderTab();
    await user.click(await screen.findByText("results"));
    await screen.findByText("psm.tsv");
    await user.click(screen.getByText("results")); // 收起：筛选照样能找到已加载的子项
    await user.type(screen.getByRole("textbox", { name: "按文件名筛选" }), "psm");
    const tree = screen.getByRole("tree");
    expect(within(tree).getByText("psm.tsv")).toBeInTheDocument();
    expect(within(tree).getByText("results")).toBeInTheDocument();
    expect(within(tree).queryByText("notes.md")).toBeNull();

    await user.clear(screen.getByRole("textbox", { name: "按文件名筛选" }));
    await user.type(screen.getByRole("textbox", { name: "按文件名筛选" }), "zzz");
    expect(screen.getByText("已加载的文件中没有匹配项。")).toBeInTheDocument();
  });

  it("JSON 显示成可折叠的树；解析不了（只读了开头）就按原文显示并说明", async () => {
    stubBackend();
    renderTab({ params: { path: `${WS}/results/summary.json` } });
    const json = await screen.findByTestId("json-tree");
    expect(within(json).getByText("71448")).toBeInTheDocument();
    cleanup();
    renderTab({ params: { path: `${WS}/results/broken.json` } });
    expect(
      await screen.findByText(/无法按 JSON 解析/),
    ).toBeInTheDocument();
    expect(screen.getByTestId("text-lines")).toHaveTextContent('{"a": [1, 2,');
    expect(screen.getByText(/仅显示前 1 行/)).toBeInTheDocument();
  });

  it("读不了的文件给出可读的原因，而不是后端的英文报错", async () => {
    stubBackend();
    renderTab({ params: { path: "/elsewhere/secret.txt" } });
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "该文件不在本对话的工作区内，无法读取。",
    );
  });

  it("选中的 TSV 渲染成表格，行数大于 0", async () => {
    stubBackend();
    renderTab({ params: { path: `${WS}/results/psm.tsv` } });
    const table = await screen.findByTestId("files-preview-table");
    await waitFor(() =>
      expect(table.querySelectorAll("tbody tr").length).toBe(2),
    );
    expect(screen.getByText("PEPTIDEK")).toBeInTheDocument();
  });

  it("「在对话中引用」把绝对路径交给输入框", async () => {
    stubBackend();
    const user = userEvent.setup();
    const { insertIntoComposer } = renderTab({
      params: { path: `${WS}/results/psm.tsv` },
    });
    await user.click(screen.getByTestId("files-cite"));
    expect(insertIntoComposer).toHaveBeenCalledWith(`${WS}/results/psm.tsv`);
  });

  it("没选文件时「在对话中引用」是禁用的", async () => {
    stubBackend();
    renderTab();
    expect(screen.getByTestId("files-cite")).toBeDisabled();
  });

  it("二进制文件给提示，不是报错", async () => {
    stubBackend();
    renderTab({ params: { path: `${WS}/blob.pepindex` } });
    expect(
      await screen.findByText("二进制文件，不提供预览。"),
    ).toBeInTheDocument();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("工作区外的数据目录单列一组", async () => {
    stubBackend();
    renderTab();
    expect(await screen.findByText("已添加的数据目录")).toBeInTheDocument();
    expect(screen.getByText("project_raw")).toBeInTheDocument();
  });

  it("标签切走（active=false）时不发任何请求——保活的标签必须自己停手", async () => {
    stubBackend();
    renderTab({ active: false });
    await waitFor(() => expect(screen.queryByText("results")).toBeNull());
    const calls = (globalThis.fetch as unknown as { mock: { calls: unknown[][] } })
      .mock.calls.map((c) => String(c[0]));
    expect(calls.filter((u) => u === "/api/list-dir")).toHaveLength(0);
    expect(calls.filter((u) => u.startsWith("/api/workspace-file"))).toHaveLength(0);
  });

  // P3-D3 / X18：Bruker `.d` 是目录，作为一个数据单元，不展开成内部文件。
  it("工作区里的 .d 目录是一个数据单元：标「数据目录」、不展开、选中给出说明而不预览", async () => {
    stubBackend();
    const user = userEvent.setup();
    const { setParams } = renderTab();
    await user.click(await screen.findByText("runs"));
    const unit = (await screen.findByText("hek_C04.d")).closest("[role=treeitem]")!;
    expect(unit).toHaveAttribute("data-unit", "true");
    expect(unit).not.toHaveAttribute("aria-expanded");
    expect(within(unit as HTMLElement).getByText("数据目录")).toBeInTheDocument();
    await user.click(unit);
    // 点它不会去列目录（不展开成内部文件），而是当作选中项
    const listed = (fetch as ReturnType<typeof vi.fn>).mock.calls
      .filter((c) => String(c[0]) === "/api/list-dir")
      .map((c) => JSON.parse(String(c[1].body)).path);
    expect(listed).not.toContain(`${WS}/runs/hek_C04.d`);
    expect(setParams).toHaveBeenCalledWith({ path: `${WS}/runs/hek_C04.d` });
  });

  // L9 §3.2: a data directory the user added is an ordinary folder, not one data unit.
  it("深链指到添加的数据目录本身：不当作数据单元", async () => {
    stubBackend();
    renderTab({ params: { path: "/data/project_raw" } });
    await screen.findByText("project_raw");
    expect(screen.queryByTestId("files-unit-note")).toBeNull();
  });

  it("添加的数据目录在组里是普通目录：点开逐层列出，里面的文件可以预览", async () => {
    stubBackend();
    const user = userEvent.setup();
    const { setParams } = renderTab();
    const dir = (await screen.findByText("project_raw")).closest("[role=treeitem]")!;
    expect(dir).not.toHaveAttribute("data-unit");
    expect(dir).toHaveAttribute("aria-expanded", "false");
    await user.click(dir);
    expect(dir).toHaveAttribute("aria-expanded", "true");
    // a Bruker run inside it is still one data unit
    const unit = (await screen.findByText("run_A.d")).closest("[role=treeitem]")!;
    expect(unit).toHaveAttribute("data-unit", "true");
    await user.click(screen.getByText("ids.tsv"));
    expect(setParams).toHaveBeenCalledWith({ path: "/data/project_raw/ids.tsv" });
    await user.click(dir);
    expect(screen.queryByText("ids.tsv")).toBeNull();
  });

  it("选中添加的数据目录里的文件：照常预览", async () => {
    stubBackend();
    renderTab({ params: { path: "/data/project_raw/ids.tsv" } });
    expect(await screen.findByText("OUTSIDEK")).toBeInTheDocument();
    expect(screen.queryByTestId("files-unit-note")).toBeNull();
  });

  // P3-D3 修复轮 1（cx 首轮审查）
  const fileReads = () =>
    (fetch as ReturnType<typeof vi.fn>).mock.calls.filter((c) =>
      String(c[0]).startsWith("/api/workspace-file"),
    );

  it("选中工作区里的 .d 后，父目录收起（行不在树里）仍是数据单元，不发起文件预览请求", async () => {
    stubBackend();
    // 深链直接给出 .d 路径，父目录 runs 从未展开：树里没有这一行。
    renderTab({ params: { path: `${WS}/runs/hek_C04.d` } });
    expect(await screen.findByTestId("files-unit-note")).toBeInTheDocument();
    expect(fileReads()).toHaveLength(0);
  });

  it("筛选把 .d 那一行滤掉之后，选中的 .d 仍是数据单元", async () => {
    stubBackend();
    const user = userEvent.setup();
    renderTab({ params: { path: `${WS}/runs/hek_C04.d` } });
    await screen.findByTestId("files-unit-note");
    await user.type(screen.getByPlaceholderText("按文件名筛选"), "zzz-no-such");
    expect(screen.getByTestId("files-unit-note")).toBeInTheDocument();
    expect(fileReads()).toHaveLength(0);
  });

  it("数据目录列表加载失败：给出书面说明", async () => {
    stubBackend();
    threadHandler = async () => reply(500, {});
    renderTab();
    expect(await screen.findByRole("alert")).toHaveTextContent("无法取得已添加的数据目录列表");
  });

  it("P2-2: 演示工作区根目录与路径提示隐藏内部 UUID，真实路径引用与普通工作区保持不变", async () => {
    const demoUuid = "d34faf40-0b47-4959-8689-1f0ac1234567";
    const demoWs = `/w/.studio-demo-workspaces/${demoUuid}`;
    DIRS[demoWs] = [
      { name: "runs", is_dir: true },
      { name: "a.csv", is_dir: false, size: 12 },
    ];
    DIRS[`${demoWs}/runs`] = [{ name: "b.csv", is_dir: false, size: 5 }];
    FILES[`${demoWs}/runs/b.csv`] = {
      status: 200,
      body: { ok: true, path: `${demoWs}/runs/b.csv`, bytes: 5, truncated: false, text: "x\n1\n" },
    };

    try {
      stubBackend();
      const user = userEvent.setup();
      const { setParams, insertIntoComposer } = renderTab({ workspace: demoWs });

      expect(await screen.findByText("a.csv")).toBeInTheDocument();
      const navZh = screen.getByRole("navigation");
      expect(navZh).toHaveTextContent("本次对话的工作区");
      expect(navZh.textContent).not.toContain(demoUuid);
      expect(navZh.getAttribute("title")).toBe("本次对话的工作区");

      await user.click(screen.getByText("runs"));
      await user.click(await screen.findByText("b.csv"));
      expect(setParams).toHaveBeenCalledWith({ path: `${demoWs}/runs/b.csv` });

      cleanup();
      stubBackend();
      renderTab({
        workspace: demoWs,
        params: { path: `${demoWs}/runs/b.csv` },
        insertIntoComposer,
      });
      const navSelected = await screen.findByRole("navigation");
      expect(navSelected).toHaveTextContent("本次对话的工作区");
      expect(navSelected).toHaveTextContent("runs");
      expect(navSelected).toHaveTextContent("b.csv");
      expect(navSelected.textContent).not.toContain(demoUuid);
      expect(navSelected.getAttribute("title")).toBe("本次对话的工作区/runs/b.csv");

      await user.click(screen.getByTestId("files-cite"));
      expect(insertIntoComposer).toHaveBeenCalledWith(`${demoWs}/runs/b.csv`);

      cleanup();
      stubBackend();
      window.localStorage.setItem(LANG_STORAGE_KEY, "en");
      render(
        <LangProvider>
          <FilesTab
            threadId="thread-1"
            workspace={demoWs}
            active={true}
            params={{}}
            setParams={vi.fn()}
            requestFocus={vi.fn()}
            insertIntoComposer={vi.fn()}
            closeDock={vi.fn()}
          />
        </LangProvider>,
      );
      const navEn = await screen.findByRole("navigation");
      expect(await within(navEn).findByText("This conversation's workspace")).toBeInTheDocument();
      expect(navEn.getAttribute("title")).toBe("This conversation's workspace");
      expect(navEn.textContent).not.toContain(demoUuid);

      // Equivalence: ordinary non-demo workspace keeps basename + raw path title unchanged.
      cleanup();
      stubBackend();
      window.localStorage.setItem(LANG_STORAGE_KEY, "zh");
      renderTab({ params: { path: `${WS}/results/psm.tsv` } });
      const navRegular = await screen.findByRole("navigation");
      expect(within(navRegular).getByText("thread-1")).toBeInTheDocument();
      expect(navRegular.getAttribute("title")).toBe(`${WS}/results/psm.tsv`);
    } finally {
      delete DIRS[demoWs];
      delete DIRS[`${demoWs}/runs`];
      delete FILES[`${demoWs}/runs/b.csv`];
    }
  });

  it("在「运行产物」分组下只列出 .msryzen/runs/<run_id>/，不查询或展示 .msryzen/ 下其他目录", async () => {
    DIRS[`${WS}/.msryzen/runs`] = [{ name: "run-001", is_dir: true }];
    DIRS[`${WS}/.msryzen/runs/run-001`] = [{ name: "out.tsv", is_dir: false, size: 100 }];
    DIRS[`${WS}/.msryzen/state`] = [{ name: "secret.db", is_dir: false, size: 50 }];
    try {
      stubBackend();
      const user = userEvent.setup();
      const { setParams } = renderTab();
      expect(await screen.findByText("运行产物")).toBeInTheDocument();
      const runDir = await screen.findByRole("treeitem", { name: /run-001/ });
      await user.click(runDir);
      const outFile = await screen.findByRole("treeitem", { name: /out\.tsv/ });
      await user.click(outFile);
      expect(setParams).toHaveBeenCalledWith({ path: `${WS}/.msryzen/runs/run-001/out.tsv` });
      expect(screen.queryByText("secret.db")).toBeNull();
      const listedPaths = (fetch as ReturnType<typeof vi.fn>).mock.calls
        .filter((c) => String(c[0]) === "/api/list-dir")
        .map((c) => JSON.parse(String(c[1].body)).path);
      expect(listedPaths).not.toContain(`${WS}/.msryzen`);
      expect(listedPaths).not.toContain(`${WS}/.msryzen/state`);
    } finally {
      delete DIRS[`${WS}/.msryzen/runs`];
      delete DIRS[`${WS}/.msryzen/runs/run-001`];
      delete DIRS[`${WS}/.msryzen/state`];
    }
  });
});
