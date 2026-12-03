// 四个管理页的共用骨架（轨道 settings-shell，Task 2）。
//
// 这里钉住的是**各页都要遵守的表达方式**：状态永远带文字、坏条目的原因单独出现
// 且带统一的 testid、空状态不留白板、每页都有 `region` + `h2` 这对锚点。技能、
// 记忆、连接三页接进来时，这些断言就是它们的契约。
import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import {
  EmptyState,
  InvalidReason,
  SettingsPageFrame,
  StatusPill,
} from "./index";

describe("设置页共用骨架", () => {
  it("状态徽章：颜色之外一定还有文字，并留下给 e2e 的定位点", () => {
    render(
      <>
        <StatusPill status="available" tone="ok" label="可用" />
        <StatusPill status="disabled" tone="off" label="已停用" />
        <StatusPill status="invalid" tone="error" label="加载失败" />
      </>,
    );

    for (const [status, text] of [
      ["available", "可用"],
      ["disabled", "已停用"],
      ["invalid", "加载失败"],
    ]) {
      const pill = document.querySelector(`[data-status="${status}"]`)!;
      // 关键的一条：文字自己就说明了状态，不靠颜色单独表意。
      expect(pill).toHaveTextContent(text);
    }
  });

  it("坏条目的原因：单独出现、testid 统一、完整原因留在 title 上", () => {
    render(<InvalidReason name="broken-pack" reason="unknown manifest keys: foo" />);

    const reason = screen.getByTestId("invalid-reason-broken-pack");
    expect(reason).toHaveTextContent("unknown manifest keys: foo");
    // 一整条后端报错铺开会把表格撑垮，所以截断显示、完整内容挂 title。
    expect(reason).toHaveClass("truncate");
    expect(reason).toHaveAttribute("title", "unknown manifest keys: foo");
  });

  it("空状态：说明这一类是什么，不留白板", () => {
    render(<EmptyState>无匹配的工具</EmptyState>);
    expect(screen.getByText("无匹配的工具")).toBeInTheDocument();
  });

  it("页框：section 的可访问名字与 h2 标题，是「现在这页是什么」的锚点", () => {
    render(
      <SettingsPageFrame title="工具管理" toolbar={<div>筛选</div>}>
        <div>内容</div>
      </SettingsPageFrame>,
    );

    const region = screen.getByRole("region", { name: "工具管理" });
    expect(within(region).getByRole("heading", { name: "工具管理" })).toBeInTheDocument();
    expect(within(region).getByText("筛选")).toBeInTheDocument();
    expect(within(region).getByText("内容")).toBeInTheDocument();
  });
});
