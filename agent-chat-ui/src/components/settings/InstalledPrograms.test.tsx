// 设置 → 已装工具（desk-S2D）。钉住四件事：
//
//  1. 列表 = 发现到的候选 + 发现没覆盖到的确认记录，各一行，状态带文字；
//  2. 确认与撤销各打一次对应的 POST，先经 window.confirm，成功后重拉；
//  3. 页上写明确认记录挡不住已获准运行的代码（设计稿 §1），不写成「agent 改不了」；
//  4. 中英两种界面都有完整文案。
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LANG_STORAGE_KEY, LangProvider } from "@/i18n";

import { InstalledPrograms } from "./InstalledPrograms";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

const MQ = "C:\\Program Files\\MaxQuant\\bin\\MaxQuantCmd.exe";
const DIANN = "C:\\Program Files\\DIA-NN\\1.9\\DiaNN.exe";
const OLD = "D:\\old\\toppic.exe";

const LIST = {
  candidates: [
    { tool: "maxquant", label: "MaxQuant", path: MQ, found_by: "registry",
      version: "2.6.1.0", version_source: "registry", state: "unconfirmed" },
    { tool: "diann", label: "DIA-NN", path: DIANN, found_by: "common_dir",
      version: "1.9.2.0", version_source: "file_resource", state: "confirmed" },
  ],
  records: [
    { path: DIANN, sha256: "a", size: 1, mtime_ns: 1, confirmed_at: "x", label: "DIA-NN",
      revoked_at: null, state: "confirmed" },
    { path: OLD, sha256: "b", size: 1, mtime_ns: 1, confirmed_at: "x", label: null,
      revoked_at: null, state: "stale" },
  ],
};

type Call = { url: string; method: string; body?: string };

function stubFetch(list: unknown = LIST) {
  const calls: Call[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const method = (init?.method ?? "GET").toUpperCase();
      calls.push({ url: String(input), method, body: init?.body as string | undefined });
      const body = method === "POST" ? { record: {} } : list;
      return { ok: true, status: 200, json: async () => body } as Response;
    }),
  );
  return calls;
}

beforeEach(() => {
  window.localStorage.removeItem(LANG_STORAGE_KEY);
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("设置 → 已装工具", () => {
  it("候选与没被发现覆盖的确认记录各一行，状态带文字", async () => {
    stubFetch();
    render(<InstalledPrograms />);
    const page = await screen.findByRole("region", { name: "已装工具" });

    const mq = await within(page).findByTestId(`program-row-${MQ}`);
    expect(mq).toHaveTextContent("MaxQuant");
    expect(mq).toHaveTextContent("2.6.1.0");
    expect(mq).toHaveTextContent("安装记录");
    expect(within(mq).getByText("未确认")).toHaveAttribute("data-status", "unconfirmed");
    expect(within(mq).getByRole("button", { name: "确认" })).toBeInTheDocument();

    const dn = within(page).getByTestId(`program-row-${DIANN}`);
    expect(within(dn).getByText("已确认")).toBeInTheDocument();
    // 同一路径既被发现又有记录：发现给的版本与来源不能被记录那一行盖掉。
    expect(dn).toHaveTextContent("1.9.2.0");
    expect(dn).toHaveTextContent("常见安装目录");
    expect(within(dn).getByRole("button", { name: "撤销" })).toBeInTheDocument();

    const old = within(page).getByTestId(`program-row-${OLD}`);
    expect(old).toHaveTextContent("确认记录");
    expect(old).toHaveTextContent("toppic.exe");
    expect(within(old).getByText("已失效")).toBeInTheDocument();
    expect(within(old).getByRole("button", { name: "重新确认" })).toBeInTheDocument();

    // DIA-NN 同时是候选与记录，只算一行。
    expect(within(page).getAllByTestId(/^program-row-/)).toHaveLength(3);
    expect(screen.getByTestId("trust-counts")).toHaveTextContent("找到 2 个 · 已确认 1 个");
  });

  it("确认：先问一次，再 POST confirm，成功后重拉", async () => {
    const calls = stubFetch();
    const ask = vi.spyOn(window, "confirm").mockReturnValue(true);
    const user = userEvent.setup();
    render(<InstalledPrograms />);
    const row = await screen.findByTestId(`program-row-${MQ}`);
    await user.click(within(row).getByRole("button", { name: "确认" }));

    expect(ask.mock.calls[0][0]).toContain(MQ);
    expect(ask.mock.calls[0][0]).toContain("全部权限");
    await waitFor(() => expect(calls.filter((c) => c.method === "GET")).toHaveLength(2));
    const post = calls.find((c) => c.method === "POST")!;
    expect(post.url).toMatch(/\/api\/tool-trust\/programs\/confirm$/);
    expect(JSON.parse(post.body!)).toEqual({ path: MQ, label: "MaxQuant" });
  });

  it("撤销走 revoke；取消提示框则什么都不发", async () => {
    const calls = stubFetch();
    const ask = vi.spyOn(window, "confirm").mockReturnValueOnce(false).mockReturnValueOnce(true);
    const user = userEvent.setup();
    render(<InstalledPrograms />);
    const row = await screen.findByTestId(`program-row-${DIANN}`);

    await user.click(within(row).getByRole("button", { name: "撤销" }));
    expect(calls.filter((c) => c.method === "POST")).toHaveLength(0);

    await user.click(within(row).getByRole("button", { name: "撤销" }));
    await waitFor(() => expect(calls.filter((c) => c.method === "POST")).toHaveLength(1));
    const post = calls.find((c) => c.method === "POST")!;
    expect(post.url).toMatch(/\/api\/tool-trust\/programs\/revoke$/);
    expect(JSON.parse(post.body!)).toEqual({ path: DIANN });
    expect(ask).toHaveBeenCalledTimes(2);
  });

  it("写明挡不住已获准运行的代码，并按后端 sandbox_profile 选择说明", async () => {
    stubFetch({ ...LIST, platform: "linux", sandbox_profile: "desktop" });
    render(<InstalledPrograms />);
    const limit = await screen.findByTestId("trust-limit");
    expect(limit).toHaveTextContent("挡不住已经获准运行的代码");
    expect(limit.textContent).not.toMatch(/改不了/);
    const note = await screen.findByTestId("trust-not-applied");
    expect(note).toHaveTextContent("桌面模式");
    expect(note).toHaveTextContent("无隔离环境");
    expect(note.textContent).not.toContain("由隔离环境把关");
  });

  it("sandbox 模式下显示隔离环境说明", async () => {
    stubFetch({ ...LIST, platform: "linux", sandbox_profile: "sandbox" });
    render(<InstalledPrograms />);
    const note = await screen.findByTestId("trust-not-applied");
    expect(note).toHaveTextContent("由隔离环境把关");
  });

  it("英文界面", async () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "en");
    stubFetch();
    render(
      <LangProvider>
        <InstalledPrograms />
      </LangProvider>,
    );
    const page = await screen.findByRole("region", { name: "Installed programs" });
    const mq = await within(page).findByTestId(`program-row-${MQ}`);
    expect(within(mq).getByText("Not confirmed")).toBeInTheDocument();
    expect(within(mq).getByRole("button", { name: "Confirm" })).toBeInTheDocument();
    expect(within(page).getByTestId(`program-row-${OLD}`)).toHaveTextContent("Lapsed");
    expect(screen.getByTestId("trust-limit")).toHaveTextContent("do not stop code that has already been allowed to run");
  });

  it("读取失败时说明原因，不留白板", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => ({ ok: false, status: 500, json: async () => ({}) }) as Response));
    render(<InstalledPrograms />);
    expect(await screen.findByText(/已装工具的信息暂时无法读取/)).toHaveTextContent("HTTP 500");
  });
});
