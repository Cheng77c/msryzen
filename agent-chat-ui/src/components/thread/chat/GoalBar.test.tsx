/** GoalBar tests: L7-1b status codes, active duration, sample manifest i18n, agent note, and end dialog. */
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LangProvider, useLang } from "@/i18n";
import { acceptGoalClosure, extendGoal, endGoal, fetchGoal, patchGoalLedger, type ThreadGoal } from "@/lib/goal-api";

import { GoalBar } from "./GoalBar";

const calls: { url: string; method: string; body?: string; cache?: RequestCache }[] = [];
let activeTrees: unknown[] = [];
let activeSweeps: unknown[] = [];
let sweepLoadStatus = 200;

beforeEach(() => {
  calls.length = 0;
  activeTrees = [];
  activeSweeps = [];
  sweepLoadStatus = 200;
  window.localStorage.clear();
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const method = init?.method ?? "GET";
      calls.push({ url, method, body: init?.body as string | undefined, cache: init?.cache });
      if (url.includes("/trees?")) {
        return new Response(JSON.stringify({ trees: activeTrees }), { status: 200 });
      }
      if (url.includes("/autosearch?")) {
        if (sweepLoadStatus >= 400) {
          return new Response(JSON.stringify({ detail: "autosearch unavailable" }), { status: sweepLoadStatus });
        }
        return new Response(JSON.stringify({ runs: activeSweeps }), { status: 200 });
      }
      return new Response(JSON.stringify({ goal: null, available: true }), { status: 200 });
    }),
  );
});
afterEach(() => {
  cleanup();
  window.localStorage.clear();
  vi.unstubAllGlobals();
});

function goal(over: Partial<ThreadGoal> = {}): ThreadGoal {
  return {
    objective: "复现论文图 3",
    status: "active",
    cause: null,
    wait: null,
    created_at: Date.now() / 1000 - 1800,
    updated_at: Date.now() / 1000,
    turns: 4,
    active_seconds: 1800,
    tokens: 12000,
    tokens_total_incl_cache: 15000,
    budget: { max_turns: 60, max_hours: 24, max_turn_calls: 60, max_tokens: 8_000_000 },
    ledger: { items: [], state: "draft", confirmed_by_user: false, pending_changes: [] },
    last_verification: null,
    auto_approvals: 2,
    declines: 0,
    agent_note: null,
    usage_final: null,
    ...over,
  };
}

function state(g: ThreadGoal | null) {
  return { goal: g, available: true, refresh: vi.fn(async () => {}), setState: vi.fn() };
}

function LangSwitcher({ target }: { target: "zh" | "en" }) {
  const { setLang } = useLang();
  return (
    <button type="button" data-testid="switch-lang" onClick={() => setLang(target)}>
      switch
    </button>
  );
}

describe("GoalBar", () => {
  it("没有目标时不出现", () => {
    render(<GoalBar threadId="t1" goalState={state(null)} awaitingApproval={false} />);
    expect(screen.queryByTestId("goal-bar")).toBeNull();
  });

  it("进行中：状态 + 目标原文 + 轮数；有审批卡时说等待批准", () => {
    const { rerender } = render(
      <GoalBar threadId="t1" goalState={state(goal())} awaitingApproval={false} />,
    );
    expect(screen.getByTestId("goal-status")).toHaveTextContent("进行中");
    expect(screen.getByText("· 复现论文图 3")).toBeInTheDocument();
    expect(screen.getByText(/第 4 轮/)).toBeInTheDocument();
    rerender(<GoalBar threadId="t1" goalState={state(goal())} awaitingApproval />);
    expect(screen.getByTestId("goal-status")).toHaveTextContent("等待批准");
  });

  it("wait_kind=sample_manifest 在中英两种语言下输出对应 i18n 文案并单独展示 agent 说明", async () => {
    const waitingGoal = goal({
      status: "waiting_user",
      wait: { kind: "sample_manifest", params: { names: ["batch-a"] } },
      agent_note: "Need manifest confirmation before search",
    });
    render(
      <LangProvider>
        <LangSwitcher target="en" />
        <GoalBar threadId="t1" goalState={state(waitingGoal)} awaitingApproval={false} />
      </LangProvider>,
    );
    await userEvent.click(screen.getByRole("button", { expanded: false }));
    expect(screen.getByText(/batch-a/)).toBeInTheDocument();
    expect(screen.getByText(/样本清单/)).toBeInTheDocument();
    expect(screen.getByText(/Need manifest confirmation before search/)).toBeInTheDocument();

    await userEvent.click(screen.getByTestId("switch-lang"));
    expect(screen.getByTestId("goal-status")).toHaveTextContent("Waiting for user");
    expect(screen.getByText(/sample list.*batch-a|batch-a.*sample list/i)).toBeInTheDocument();
  });

  it("暂停、继续、结束确认框与清除各调对应接口", async () => {
    activeTrees = [{
      root_id: "r1",
      root_input_path: "/in.mzML",
      display_name: "s1",
      updated_at: "2027-01-01T00:00:00Z",
      nodes: [{ node_id: "n1", tool: "topfd", status: "RUNNING", started_at: new Date(Date.now() - 120_000).toISOString() }],
    }];
    const s = state(goal());
    const { rerender } = render(<GoalBar threadId="t1" goalState={s} awaitingApproval={false} />);
    await userEvent.click(screen.getByRole("button", { name: "暂停" }));
    expect(calls.at(-1)).toMatchObject({ method: "PATCH", body: JSON.stringify({ status: "paused" }) });
    expect(calls.at(-1)?.url).toMatch(/\/threads\/t1\/goal$/);
    expect(s.refresh).toHaveBeenCalled();

    rerender(<GoalBar threadId="t1" goalState={state(goal({ status: "paused", cause: "user" }))} awaitingApproval={false} />);
    await userEvent.click(screen.getByRole("button", { name: "继续" }));
    expect(calls.at(-1)).toMatchObject({ method: "PATCH", body: JSON.stringify({ status: "active" }) });

    await userEvent.click(screen.getByRole("button", { name: "结束" }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toBeInTheDocument();
    await waitFor(() => expect(dialog).toHaveTextContent(/topfd/));

    await userEvent.click(screen.getByRole("button", { name: /结束并取消/ }));
    expect(calls.at(-1)).toMatchObject({
      method: "POST",
      body: JSON.stringify({ cancel_runs: true }),
    });
    expect(calls.at(-1)?.url).toMatch(/\/threads\/t1\/goal\/end$/);

    await userEvent.click(screen.getByRole("button", { name: "结束" }));
    await screen.findByRole("dialog");
    await userEvent.click(screen.getByRole("button", { name: /作业继续运行/ }));
    expect(calls.at(-1)).toMatchObject({
      method: "POST",
      body: JSON.stringify({ cancel_runs: false }),
    });
  });

  it("elapsed 直接使用后端 active_seconds（不含暂停时长）", () => {
    const created = Date.now() / 1000 - 18 * 3600;
    render(
      <GoalBar
        threadId="t1"
        goalState={state(goal({ status: "complete", created_at: created, active_seconds: 5.2 * 3600 }))}
        awaitingApproval={false}
      />,
    );
    expect(screen.getByText(/5\.2 h/)).toBeInTheDocument();
    expect(screen.queryByText(/18\.0 h/)).toBeNull();
  });

  it("终态目标（complete / ended）只给「清除」并调用 DELETE", async () => {
    const { rerender } = render(
      <GoalBar threadId="t1" goalState={state(goal({ status: "complete" }))} awaitingApproval={false} />,
    );
    expect(screen.getByRole("button", { name: "清除" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "暂停" })).toBeNull();

    rerender(<GoalBar threadId="t1" goalState={state(goal({ status: "ended" }))} awaitingApproval={false} />);
    await userEvent.click(screen.getByRole("button", { name: "清除" }));
    expect(calls.at(-1)).toMatchObject({ method: "DELETE" });
    expect(calls.at(-1)?.url).toMatch(/\/threads\/t1\/goal$/);
  });

  it("结束弹窗查询 /autosearch?state=RUNNING 并展示运行中的调参任务，失败时显示错误", async () => {
    activeSweeps = [{ run_id: "sw-1", state: "RUNNING", created_at: new Date(Date.now() - 180_000).toISOString() }];
    render(<GoalBar threadId="t1" goalState={state(goal())} awaitingApproval={false} />);
    await userEvent.click(screen.getByRole("button", { name: "结束" }));
    const dialog = await screen.findByRole("dialog");
    await waitFor(() => expect(dialog).toHaveTextContent(/自动调参搜索/));
    expect(calls.some((c) => c.url.includes("/autosearch?") && c.url.includes("state=RUNNING"))).toBe(true);
    await userEvent.click(screen.getByRole("button", { name: "取消" }));

    sweepLoadStatus = 500;
    await userEvent.click(screen.getByRole("button", { name: "结束" }));
    const errDialog = await screen.findByRole("dialog");
    await waitFor(() => expect(errDialog).toHaveTextContent(/autosearch unavailable/));
    expect(errDialog).not.toHaveTextContent("当前会话没有运行中的作业");
  });

  it("goal-api 请求使用 cache: no-store 并用 apiError 处理 FastAPI detail 数组", async () => {
    await fetchGoal("t1");
    expect(calls.at(-1)?.cache).toBe("no-store");

    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ detail: [{ loc: ["body"], msg: "bad" }] }), { status: 422 })),
    );
    await expect(endGoal("t1", false)).rejects.toThrow("HTTP 422");
  });

  it("budget_paused 渲染预算卡片：派生触发项、台账统计、在途作业，并按 ×1 默认值提交 PATCH extend", async () => {
    activeTrees = [{
      root_id: "r1",
      nodes: [{ node_id: "n-run", tool: "topfd", status: "RUNNING", started_at: new Date(Date.now() - 120_000).toISOString() }],
    }];
    activeSweeps = [{ run_id: "sw-1", state: "RUNNING", created_at: new Date(Date.now() - 180_000).toISOString() }];
    const s = state(goal({
      status: "budget_paused",
      turns: 60,
      active_seconds: 3600,
      tokens: 500_000,
      budget: { max_turns: 60, max_hours: 24, max_turn_calls: 60, max_tokens: 8_000_000 },
      ledger: {
        items: [
          { id: "R1", excerpt: "Quantify cohort", check: "run", status: "proven", last_failures: [] },
          { id: "R2", excerpt: "Check FDR", check: "replay", status: "failed", last_failures: ["replay_mismatch"] },
        ],
        state: "frozen",
        confirmed_by_user: true,
        pending_changes: [],
      },
    }));
    render(
      <LangProvider>
        <LangSwitcher target="en" />
        <GoalBar threadId="t1" goalState={s} awaitingApproval={false} />
      </LangProvider>,
    );

    const card = screen.getByTestId("goal-budget-card");
    expect(card).toHaveTextContent(/触发项：回合数/);
    expect(card).toHaveTextContent(/60 \/ 60 轮/);
    expect(card).toHaveTextContent(/已证明 1/);
    expect(card).toHaveTextContent(/失败 1/);
    await waitFor(() => expect(card).toHaveTextContent(/topfd/));
    expect(card).toHaveTextContent(/自动调参搜索/);

    // Expand ledger item failure details.
    await userEvent.click(screen.getByRole("button", { name: "查看明细" }));
    expect(screen.getByTestId("goal-budget-ledger-items")).toHaveTextContent(/replay_mismatch/);

    // Only triggered dimension ('turns') input is shown, defaulting to 1x current limit (60).
    const turnsInput = screen.getByLabelText("追加轮数") as HTMLInputElement;
    expect(turnsInput.value).toBe("60");
    expect(screen.queryByLabelText("追加 tokens")).toBeNull();

    await userEvent.click(screen.getByRole("button", { name: "追加并继续" }));
    expect(calls.at(-1)).toMatchObject({
      method: "PATCH",
      body: JSON.stringify({ status: "active", extend: { turns: 60 } }),
    });
    expect(s.refresh).toHaveBeenCalled();

    // Custom user delta + invalid delta rejection (<= used).
    await userEvent.clear(turnsInput);
    await userEvent.type(turnsInput, "10");
    await userEvent.click(screen.getByRole("button", { name: "追加并继续" }));
    expect(calls.at(-1)).toMatchObject({
      method: "PATCH",
      body: JSON.stringify({ status: "active", extend: { turns: 10 } }),
    });

    await userEvent.clear(turnsInput);
    await userEvent.type(turnsInput, "0");
    await userEvent.click(screen.getByRole("button", { name: "追加并继续" }));
    expect(screen.getByRole("alert")).toHaveTextContent(/须大于已用量|greater|exceeds/i);

    // Switching language to English renders localized budget card labels.
    await userEvent.click(screen.getByTestId("switch-lang"));
    expect(screen.getByTestId("goal-budget-card")).toHaveTextContent(/Triggered: Turns/);
    expect(screen.getByRole("button", { name: "Extend & continue" })).toBeInTheDocument();

    // extendGoal helper sends PATCH {status: "active", extend}.
    await extendGoal("t1", { tokens: 1000 });
    expect(calls.at(-1)).toMatchObject({
      method: "PATCH",
      body: JSON.stringify({ status: "active", extend: { tokens: 1000 } }),
    });
  });

  it("冻结但未确认的需求清单直接展示并支持一键确认、平台兜底提示及澄清解读", async () => {
    const s = state(goal({
      ledger: {
        items: [{
          id: "R1",
          excerpt: "复现论文图 3",
          source: "objective",
          check: "judgment",
          acceptance: "完整回答目标",
          added_by: "platform",
          ambiguous: false,
          interpretations: [],
          status: "open",
          last_failures: [],
        }],
        state: "frozen",
        confirmed_by_user: false,
        pending_changes: [{ id: "chg-1", req_id: "R1", op: "modify", reason: "Need stricter FDR" }],
      },
    }));
    const { rerender } = render(
      <LangProvider>
        <GoalBar threadId="t1" goalState={s} awaitingApproval={false} />
      </LangProvider>,
    );
    expect(screen.getByTestId("goal-ledger-section")).toHaveTextContent(/待确认/);
    expect(screen.getByTestId("goal-ledger-fallback")).toHaveTextContent(/平台已按目标原文自动冻结/);
    expect(screen.getByTestId("goal-ledger-pending-changes")).toHaveTextContent(/Need stricter FDR/);

    await userEvent.click(screen.getByRole("button", { name: "确认清单" }));
    expect(calls.at(-1)).toMatchObject({
      method: "PATCH",
      body: JSON.stringify({ ledger: { confirmed: true } }),
    });

    const waitGoal = state(goal({
      status: "waiting_user",
      wait: {
        kind: "confirm_ledger",
        params: {
          ambiguous: ["R1"],
          items: [{ id: "R1", excerpt: "严格 FDR", interpretations: ["1% PSM FDR", "1% proteoform FDR"] }],
        },
      },
      ledger: {
        items: [{
          id: "R1",
          excerpt: "严格 FDR",
          source: "objective",
          check: "judgment",
          acceptance: "待选择",
          added_by: "agent",
          ambiguous: true,
          interpretations: ["1% PSM FDR", "1% proteoform FDR"],
          status: "open",
          last_failures: [],
        }],
        state: "frozen",
        confirmed_by_user: false,
        pending_changes: [],
      },
    }));
    rerender(
      <LangProvider>
        <GoalBar threadId="t1" goalState={waitGoal} awaitingApproval={false} />
      </LangProvider>,
    );
    await userEvent.click(screen.getByLabelText("1% proteoform FDR"));
    await userEvent.click(screen.getByRole("button", { name: "按所选确认并继续" }));
    expect(calls.at(-1)).toMatchObject({
      method: "PATCH",
      body: JSON.stringify({
        ledger: {
          confirmed: true,
          items: [{
            id: "R1",
            excerpt: "严格 FDR",
            check: "judgment",
            acceptance: "1% proteoform FDR",
            source: "objective",
          }],
        },
      }),
    });
  });

  it("支持在线编辑、添加与删除需求并提交 PATCH ledger", async () => {
    const g = goal({
      ledger: {
        items: [{
          id: "R1",
          excerpt: "Run workflow",
          source: "objective",
          check: "run",
          acceptance: "COMPLETED",
          added_by: "agent",
          ambiguous: false,
          interpretations: [],
          status: "open",
          last_failures: [],
        }],
        state: "frozen",
        confirmed_by_user: true,
        pending_changes: [],
      },
    });
    render(
      <LangProvider>
        <GoalBar threadId="t1" goalState={state(g)} awaitingApproval={false} />
      </LangProvider>,
    );
    await userEvent.click(screen.getByRole("button", { expanded: false }));
    await userEvent.click(screen.getByRole("button", { name: "编辑" }));
    await userEvent.click(screen.getByRole("button", { name: "添加需求" }));

    await userEvent.type(screen.getByLabelText("需求摘录 2"), "Write report");
    await userEvent.type(screen.getByLabelText("验收标准 2"), "report.md saved");
    await userEvent.click(screen.getByRole("button", { name: "保存并确认" }));

    expect(calls.at(-1)).toMatchObject({
      method: "PATCH",
      body: JSON.stringify({
        ledger: {
          confirmed: true,
          items: [
            { id: "R1", excerpt: "Run workflow", check: "run", acceptance: "COMPLETED", source: "objective" },
            { excerpt: "Write report", check: "artifact", acceptance: "report.md saved", source: "user" },
          ],
        },
      }),
    });

    await patchGoalLedger("t1", { confirmed: true });
    expect(calls.at(-1)).toMatchObject({ cache: "no-store", method: "PATCH" });
  });

  it("编辑保存失败时不关闭编辑态、保留草稿并显示错误", async () => {
    let failPatch = true;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        const method = init?.method ?? "GET";
        calls.push({ url, method, body: init?.body as string | undefined, cache: init?.cache });
        if (method === "PATCH" && failPatch) {
          return new Response(JSON.stringify({ detail: "ledger validation failed" }), { status: 400 });
        }
        return new Response(JSON.stringify({ goal: null, available: true }), { status: 200 });
      }),
    );

    const g = goal({
      ledger: {
        items: [{
          id: "R1",
          excerpt: "Run workflow",
          source: "objective",
          check: "run",
          acceptance: "COMPLETED",
          added_by: "agent",
          ambiguous: false,
          interpretations: [],
          status: "open",
          last_failures: [],
        }],
        state: "frozen",
        confirmed_by_user: true,
        pending_changes: [],
      },
    });
    const s = state(g);
    render(
      <LangProvider>
        <GoalBar threadId="t1" goalState={s} awaitingApproval={false} />
      </LangProvider>,
    );
    await userEvent.click(screen.getByRole("button", { expanded: false }));
    await userEvent.click(screen.getByRole("button", { name: "编辑" }));
    await userEvent.click(screen.getByRole("button", { name: "添加需求" }));
    await userEvent.type(screen.getByLabelText("需求摘录 2"), "Unsaved draft");
    await userEvent.type(screen.getByLabelText("验收标准 2"), "draft.txt exists");
    await userEvent.click(screen.getByRole("button", { name: "保存并确认" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(/ledger validation failed/);
    expect(screen.getByDisplayValue("Unsaved draft")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "保存并确认" })).toBeInTheDocument();
    expect(s.refresh).not.toHaveBeenCalled();

    failPatch = false;
    await userEvent.click(screen.getByRole("button", { name: "保存并确认" }));
    await waitFor(() => expect(screen.queryByRole("button", { name: "保存并确认" })).toBeNull());
    expect(s.refresh).toHaveBeenCalledTimes(1);
  });

  it("confirm_closure 展示 GoalClosureCard（建议标签、固定范围声明、接受/继续）并调用 PATCH accept_closure", async () => {
    const s = state(goal({
      status: "waiting_user",
      wait: { kind: "confirm_closure", params: { proposed_label: "complete_with_gaps" } },
    }));
    const { rerender } = render(
      <LangProvider>
        <LangSwitcher target="en" />
        <GoalBar threadId="t1" goalState={s} awaitingApproval={false} />
      </LangProvider>,
    );
    const card = screen.getByTestId("goal-closure-card");
    expect(card).toHaveTextContent(/请确认目标是否完成/);
    expect(screen.getByTestId("goal-closure-label")).toHaveTextContent(/部分完成/);
    expect(screen.getByTestId("goal-closure-scope")).toHaveTextContent(/不证明科学结论正确/);

    await userEvent.click(screen.getByRole("button", { name: "接受" }));
    expect(calls.at(-1)).toMatchObject({
      method: "PATCH",
      body: JSON.stringify({ accept_closure: true }),
    });
    expect(s.refresh).toHaveBeenCalledTimes(1);

    await userEvent.click(within(card).getByRole("button", { name: "继续" }));
    expect(calls.at(-1)).toMatchObject({
      method: "PATCH",
      body: JSON.stringify({ status: "active" }),
    });

    await userEvent.click(screen.getByTestId("switch-lang"));
    expect(screen.getByTestId("goal-closure-label")).toHaveTextContent(/Complete with gaps/);
    expect(screen.getByTestId("goal-closure-scope")).toHaveTextContent(/does not prove scientific correctness/i);
    expect(screen.getByRole("button", { name: "Accept" })).toBeInTheDocument();

    rerender(
      <LangProvider>
        <GoalBar
          threadId="t1"
          goalState={state(goal({
            status: "waiting_user",
            wait: { kind: "confirm_closure", params: { proposed_label: "impossible" } },
          }))}
          awaitingApproval={false}
        />
      </LangProvider>,
    );
    expect(screen.getByTestId("goal-closure-label")).toHaveTextContent(/无法完成|Impossible/);

    await acceptGoalClosure("t1");
    expect(calls.at(-1)).toMatchObject({
      method: "PATCH",
      body: JSON.stringify({ accept_closure: true }),
    });
  });

  it("GoalLedgerSection 展示条目核验 status、last_failures、检查类型分布与 last_verification", async () => {
    const g = goal({
      ledger: {
        items: [
          {
            id: "R1", excerpt: "Run search", check: "run",
            status: "proven", last_failures: [],
          },
          {
            id: "R2", excerpt: "Check summary", check: "artifact",
            status: "failed",
            last_failures: [{ code: "changed_after_claim", detail: "results/summary.tsv modified" }],
          },
          {
            id: "R3", excerpt: "Replay mean", check: "replay",
            status: "needs_user", last_failures: ["replay_unavailable"],
          },
          {
            id: "R4", excerpt: "Interpret hits", check: "judgment",
            status: "missing", last_failures: [],
          },
        ],
        state: "frozen",
        confirmed_by_user: true,
        pending_changes: [],
      },
      last_verification: {
        at: "2026-11-24T02:00:00Z",
        result: "failed",
        failures: [{ req_id: "R2", code: "changed_after_claim", detail: "results/summary.tsv modified" }],
      },
    });
    render(
      <LangProvider>
        <LangSwitcher target="en" />
        <GoalBar threadId="t1" goalState={state(g)} awaitingApproval={false} />
      </LangProvider>,
    );
    await userEvent.click(screen.getByRole("button", { expanded: false }));

    const dist = screen.getByTestId("goal-ledger-distribution");
    expect(dist).toHaveTextContent(/计算 1/);
    expect(dist).toHaveTextContent(/产物 1/);
    expect(dist).toHaveTextContent(/复算 1/);
    expect(dist).toHaveTextContent(/判断 1/);

    expect(screen.getByTestId("goal-ledger-status-R1")).toHaveTextContent(/已证明/);
    expect(screen.getByTestId("goal-ledger-status-R2")).toHaveTextContent(/失败/);
    expect(screen.getByTestId("goal-ledger-status-R3")).toHaveTextContent(/待确认/);
    expect(screen.getByTestId("goal-ledger-status-R4")).toHaveTextContent(/缺证据/);
    expect(screen.getByTestId("goal-ledger-failures-R2")).toHaveTextContent(/changed_after_claim: results\/summary\.tsv modified/);
    expect(screen.getByTestId("goal-ledger-failures-R3")).toHaveTextContent(/replay_unavailable/);

    const lv = screen.getByTestId("goal-last-verification");
    expect(lv).toHaveTextContent(/最近核验：失败/);
    expect(lv).toHaveTextContent(/R2 changed_after_claim: results\/summary\.tsv modified/);

    await userEvent.click(screen.getByTestId("switch-lang"));
    expect(screen.getByTestId("goal-ledger-distribution")).toHaveTextContent(/Run 1/);
    expect(screen.getByTestId("goal-ledger-status-R1")).toHaveTextContent(/Proven/);
    expect(screen.getByTestId("goal-last-verification")).toHaveTextContent(/Last verification: Failed/);
  });

  it("last_verification 的 superseded 与 void 状态在中文界面本地化映射，不透传英文原串", async () => {
    for (const rawResult of ["superseded", "void"] as const) {
      const g = goal({
        last_verification: {
          at: "2026-11-24T02:00:00Z",
          result: rawResult,
          failures: [],
        },
      });
      const { unmount } = render(
        <LangProvider>
          <GoalBar threadId="t1" goalState={state(g)} awaitingApproval={false} />
        </LangProvider>,
      );
      await userEvent.click(screen.getByRole("button", { expanded: false }));
      const lv = screen.getByTestId("goal-last-verification");
      expect(lv.textContent).not.toContain(rawResult);
      expect(lv).toHaveTextContent(/已停止|已取消|已结束/);
      unmount();
    }
  });
});
