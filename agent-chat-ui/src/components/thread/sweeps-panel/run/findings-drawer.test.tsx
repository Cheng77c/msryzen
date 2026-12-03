import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { toast } from "sonner";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { FindingsBody } from "./findings-drawer";
import { SaveFindingMemoryDialog } from "./SaveFindingMemoryDialog";
import { OutcomeCard } from "./outcome-card";
import { finishedResults, inputs } from "./fixtures.test";
import { toRunView } from "./run-view";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

type Call = { url: string; method: string; body: unknown };
let calls: Call[] = [];

beforeEach(() => {
  calls = [];
  vi.clearAllMocks();
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const body = init?.body ? JSON.parse(String(init.body)) : null;
      calls.push({ url, method: init?.method ?? "GET", body });
      return new Response("null");
    }),
  );
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function renderPanel(over = {}, threadId: string | null = "t1") {
  const onJump = vi.fn();
  const view = toRunView(inputs(over));
  render(
    <FindingsBody view={view} trialsView={null} loading={false} onJump={onJump} runId="as-joint" threadId={threadId} />,
  );
  return { onJump };
}

describe("经验库", () => {
  it("按 高杠杆 / 陷阱 / 已证伪 分组，每条可跳回来源轮", () => {
    const { onJump } = renderPanel();
    expect(screen.getByRole("tab", { name: /高杠杆/ })).toBeTruthy();
    expect(screen.getByText("num_shift 1→2 有效")).toBeTruthy();
    fireEvent.click(screen.getByText("第 1 轮"));
    expect(onJump).toHaveBeenCalledWith(1);
    fireEvent.click(screen.getByRole("tab", { name: /已证伪/ }));
    expect(screen.getByText("mass_error_tolerance 5 无效")).toBeTruthy();
    expect(screen.queryByRole("tab", { name: /已沉淀/ })).toBeNull();
  });

  it("发现不会自动入忆：没有点击确认前不发任何请求", () => {
    renderPanel();
    for (const tab of ["高杠杆", "陷阱", "已证伪"]) {
      fireEvent.click(screen.getByRole("tab", { name: new RegExp(tab) }));
      expect(screen.queryByText(/审核/)).toBeNull();
    }
    expect(calls).toEqual([]);
  });

  it("结论卡：采纳与否以留出验证为准", () => {
    render(<OutcomeCard results={finishedResults("default")} candidates={null} />);
    expect(screen.getByTestId("decision").textContent).toBe("保留默认配置");
    expect(screen.getByText(/选择偏差/)).toBeTruthy();
    expect(screen.getByText("61")).toBeTruthy();
  });

});

type Reply = { status: number; body: unknown };

function stubMemoryApi(reply: Reply) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const body = init?.body ? JSON.parse(String(init.body)) : null;
      calls.push({ url, method: init?.method ?? "GET", body });
      return new Response(JSON.stringify(reply.body), { status: reply.status });
    }),
  );
}

const posts = () => calls.filter((c) => c.method === "POST");

function openDialog() {
  renderPanel();
  fireEvent.click(within(screen.getAllByTestId("finding")[0]).getByRole("button", { name: "存入记忆" }));
  return screen.getByTestId("save-memory-dialog");
}

describe("存入记忆", () => {
  it("每条发现旁有存入记忆按钮，点开是预填的确认框，作用域锁定为本工作区", () => {
    const dialog = openDialog();
    expect((screen.getByTestId("save-memory-name") as HTMLInputElement).value).toMatch(/^[a-z0-9][a-z0-9-]{0,47}\.md$/);
    const body = (screen.getByTestId("save-memory-body") as HTMLTextAreaElement).value;
    expect(body).toContain("来自 AutoSearch as-joint 第 1 轮");
    expect(body).toContain("num_shift 1→2 有效");
    expect((screen.getByTestId("save-memory-description") as HTMLInputElement).value).toContain("num_shift 1→2 有效");
    expect(within(dialog).getByTestId("save-memory-scope").textContent).toBe("本工作区");
  });

  it("弹窗不提供写入用户作用域的开关", () => {
    const dialog = openDialog();
    expect(within(dialog).queryByRole("combobox")).toBeNull();
    expect(within(dialog).queryByRole("radio")).toBeNull();
    expect(within(dialog).queryByRole("switch")).toBeNull();
    expect(within(dialog).queryByRole("checkbox")).toBeNull();
    expect(within(dialog).queryByText(/用户偏好/)).toBeNull();
  });

  it("确认后 POST 到工作区路径并附 autosearch 证据，随后弹 toast 并置为已存入", async () => {
    stubMemoryApi({ status: 200, body: { scope: "workspace", name: "x.md" } });
    openDialog();
    const name = (screen.getByTestId("save-memory-name") as HTMLInputElement).value;
    fireEvent.click(screen.getByTestId("save-memory-confirm"));
    await waitFor(() => expect(posts()).toHaveLength(1));
    const call = posts()[0];
    expect(call.url).toBe(`/api/memory/workspace/${encodeURIComponent(name)}?thread_id=t1`);
    const sent = call.body as { description: string; body: string; evidence: unknown[] };
    expect(sent.evidence).toEqual([{ kind: "autosearch", run_id: "as-joint", tool: "toppic" }]);
    expect(sent.body).toContain("num_shift 1→2 有效");
    await waitFor(() => expect(toast.success).toHaveBeenCalled());
    expect(screen.queryByTestId("save-memory-dialog")).toBeNull();
    const first = screen.getAllByTestId("finding")[0];
    expect(within(first).getByTestId("finding-saved").textContent).toBe("已存入");
    expect(within(first).queryByRole("button", { name: "存入记忆" })).toBeNull();
  });

  it("非法文件名与空正文在提交前拦截，不发请求", () => {
    stubMemoryApi({ status: 200, body: {} });
    openDialog();
    const name = screen.getByTestId("save-memory-name");
    for (const bad of ["Bad Name.md", "../x.md", "no-suffix", ""]) {
      fireEvent.change(name, { target: { value: bad } });
      fireEvent.click(screen.getByTestId("save-memory-confirm"));
      expect(screen.getByTestId("save-memory-error").textContent).toMatch(/文件名/);
    }
    fireEvent.change(name, { target: { value: "ok-name.md" } });
    fireEvent.change(screen.getByTestId("save-memory-body"), { target: { value: "   \n " } });
    fireEvent.click(screen.getByTestId("save-memory-confirm"));
    expect(screen.getByTestId("save-memory-error").textContent).toMatch(/正文/);
    expect(posts()).toEqual([]);
  });

  it("409 重名清晰提示并保留草稿输入", async () => {
    stubMemoryApi({ status: 409, body: { detail: { code: "MEMORY_EXISTS", message: "exists" } } });
    openDialog();
    fireEvent.change(screen.getByTestId("save-memory-body"), { target: { value: "我改过的正文" } });
    fireEvent.change(screen.getByTestId("save-memory-name"), { target: { value: "mine.md" } });
    fireEvent.click(screen.getByTestId("save-memory-confirm"));
    const err = await screen.findByTestId("save-memory-error");
    expect(err.textContent).toMatch(/已存在/);
    expect((screen.getByTestId("save-memory-body") as HTMLTextAreaElement).value).toBe("我改过的正文");
    expect((screen.getByTestId("save-memory-name") as HTMLInputElement).value).toBe("mine.md");
    expect(toast.success).not.toHaveBeenCalled();
    expect(screen.queryByTestId("finding-saved")).toBeNull();
  });

  it.each([
    ["MEMORY_SENSITIVE", /敏感/],
    ["MEMORY_BAD_EVIDENCE", /证据/],
  ])("422 %s 清晰提示并保留草稿输入", async (code, pattern) => {
    stubMemoryApi({ status: 422, body: { detail: { code, message: "no" } } });
    openDialog();
    fireEvent.change(screen.getByTestId("save-memory-body"), { target: { value: "草稿正文" } });
    fireEvent.click(screen.getByTestId("save-memory-confirm"));
    const err = await screen.findByTestId("save-memory-error");
    expect(err.textContent).toMatch(pattern);
    expect((screen.getByTestId("save-memory-body") as HTMLTextAreaElement).value).toBe("草稿正文");
    expect(screen.getByTestId("save-memory-dialog")).toBeTruthy();
  });

  it("已知验证结论时，预填正文带运行号与指标口径", () => {
    renderPanel({ results: finishedResults("tuned") });
    fireEvent.click(within(screen.getAllByTestId("finding")[0]).getByRole("button", { name: "存入记忆" }));
    const body = (screen.getByTestId("save-memory-body") as HTMLTextAreaElement).value;
    expect(body).toContain("来自 AutoSearch as-joint 第 1 轮");
    expect(body).toContain("1% FDR, validation=holdout, decision=tuned");
  });

  it("没有会话时存入按钮禁用并给出说明，点击不发请求", () => {
    stubMemoryApi({ status: 200, body: {} });
    renderPanel({}, null);
    const first = screen.getAllByTestId("finding")[0];
    const btn = within(first).getByRole("button", { name: "存入记忆" });
    expect(btn).toBeDisabled();
    expect(within(first).getByTestId("save-memory-hint").textContent).toMatch(/会话/);
    fireEvent.click(btn);
    expect(screen.queryByTestId("save-memory-dialog")).toBeNull();
    expect(posts()).toEqual([]);
  });

  it("对话框本身在没有会话时也不会提交", () => {
    stubMemoryApi({ status: 200, body: {} });
    render(
      <SaveFindingMemoryDialog
        finding={toRunView(inputs()).findings[0]}
        runId="as-joint"
        threadId={null}
        metrics={null}
        onClose={() => {}}
        onSaved={() => {}}
      />,
    );
    expect(screen.getByTestId("save-memory-confirm")).toBeDisabled();
    fireEvent.click(screen.getByTestId("save-memory-confirm"));
    expect(posts()).toEqual([]);
  });
});
