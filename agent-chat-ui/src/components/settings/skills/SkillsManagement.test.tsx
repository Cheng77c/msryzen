// 设置 → 技能（轨道 settings-skills）。
//
// 钉住四件事：列表把来源与状态说清楚；装不上的卡排在最前且写明原因（共用骨架
// 的契约，不许藏）；详情能看到正文与「最近被谁改过」——技能资料有 agent 这第二
// 个写者，这一栏就是界面上回答它的地方；以及读不到时不留白板。
import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { SkillsManagement } from "./SkillsManagement";

const LIST = {
  skills: [
    { name: "toppic", description: "TopPIC 结果指标。", scope: "seed", implicit: true },
    { name: "manual", description: "操作手册。", scope: "global", implicit: false },
  ],
  invalid: [{ name: "broken", scope: "workspace", reason: "name must match directory name" }],
};

const DETAIL = {
  name: "toppic",
  description: "TopPIC 结果指标。",
  scope: "seed",
  implicit: true,
  body: "# TopPIC\n\n一段正文。",
  compatibility: null,
  last_updated: "2026-09-01",
  sources: [],
  problems: [],
};

/** 按 URL 回不同的桩；`fail` 里的前缀一律回 500。 */
function stubFetch(routes: Record<string, unknown>, fail: string[] = []) {
  const mock = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (fail.some((f) => url.startsWith(f))) {
      return { ok: false, status: 500, json: async () => ({}) } as Response;
    }
    const hit = Object.keys(routes).find((k) => url.startsWith(k));
    return {
      ok: hit !== undefined,
      status: hit === undefined ? 404 : 200,
      json: async () => (hit === undefined ? {} : routes[hit]),
    } as Response;
  });
  vi.stubGlobal("fetch", mock);
  return mock;
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("设置 → 技能", () => {
  it("列出每一项，标明来源，并把「仅在指定时使用」说成人话", async () => {
    stubFetch({ "/api/skills": LIST });
    render(<SkillsManagement />);

    const page = await screen.findByRole("region", { name: "技能" });
    expect(within(page).getByRole("heading", { level: 2 })).toHaveTextContent("技能");

    const toppic = await screen.findByTestId("skill-row-toppic");
    expect(toppic).toHaveTextContent("TopPIC 结果指标。");
    expect(toppic).toHaveTextContent("内置");
    expect(within(toppic).getByText("可用")).toBeInTheDocument();
    expect(within(toppic).queryByText("仅在指定时使用")).toBeNull();

    const manual = screen.getByTestId("skill-row-manual");
    expect(manual).toHaveTextContent("已添加");
    // 状态不靠颜色表意：两条都带文字。
    expect(within(manual).getByText("可用")).toBeInTheDocument();
    expect(within(manual).getByText("仅在指定时使用")).toBeInTheDocument();

    expect(screen.getByTestId("skills-counts")).toHaveTextContent("共 2 项 · 1 项无法载入");
  });

  it("装不上的卡排在最前，原因单独一行写明，不藏起来", async () => {
    stubFetch({ "/api/skills": LIST });
    render(<SkillsManagement />);

    const rows = await screen.findAllByTestId(/^skill-row-/);
    expect(rows[0]).toHaveAttribute("data-testid", "skill-row-broken");
    expect(within(rows[0]).getByText("无法载入")).toBeInTheDocument();
    expect(rows[0]).toHaveTextContent("本项目");
    expect(screen.getByTestId("invalid-reason-broken")).toHaveTextContent(
      "name must match directory name",
    );
    // 坏条目没有内容可看，不给入口。
    expect(screen.queryByTestId("skill-open-broken")).toBeNull();
  });

  it("点开一项能看到正文，再退回列表", async () => {
    stubFetch({ "/api/skills/toppic": DETAIL, "/api/skills": LIST });
    const user = userEvent.setup();
    render(<SkillsManagement />);

    await user.click(await screen.findByTestId("skill-open-toppic"));

    const body = await screen.findByTestId("skill-detail-body");
    expect(body).toHaveTextContent("一段正文。");
    expect(screen.getByText("本页仅供查阅：技能资料随产品发布，运行中不会被改写。")).toBeInTheDocument();
    // 首期只读：没有任何改写入口。
    expect(screen.queryByRole("button", { name: /撤销|回退|编辑|删除/ })).toBeNull();

    await user.click(screen.getByTestId("skill-detail-back"));
    expect(await screen.findByTestId("skill-row-toppic")).toBeInTheDocument();
  });

  it("读不到时给一句话，不留白板", async () => {
    stubFetch({}, ["/api/skills"]);
    render(<SkillsManagement />);

    expect(await screen.findByText("技能资料暂时无法读取。")).toBeInTheDocument();
  });
});
