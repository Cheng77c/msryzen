/** Context token meter tests: collapsed label, empty state, detail drawer, and cache-support reporting. */
import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { TokenMeter } from "./TokenMeter";

const stream = vi.hoisted(() => ({
  messages: [] as unknown[],
  values: {} as Record<string, unknown>,
}));
vi.mock("@/providers/Stream", () => ({ useStreamContext: () => stream }));

const ai = (input: number, cached: number, output = 100) => ({
  type: "ai",
  usage_metadata: {
    input_tokens: input,
    output_tokens: output,
    total_tokens: input + output,
    input_token_details: { cache_read: cached },
  },
});

beforeEach(() => {
  stream.messages = [];
  stream.values = {};
});
afterEach(() => {
  cleanup();
});

describe("TokenMeter", () => {
  it("没有带用量的 AI 消息时不出现", () => {
    stream.messages = [{ type: "human" }, { type: "ai" }];
    render(<TokenMeter />);
    expect(screen.queryByTestId("token-meter")).toBeNull();
  });

  it("收起时显示 上下文 / 阈值 · 缓存", () => {
    stream.messages = [ai(160000, 48000)];
    render(<TokenMeter />);
    expect(screen.getByRole("button")).toHaveTextContent("上下文 160k / 200k · 缓存 30%");
    expect(screen.getByTestId("token-meter")).toHaveAttribute("data-state", "near");
    expect(screen.getByRole("button")).toHaveTextContent("接近压缩阈值");
    expect(screen.getByTestId("token-meter-fill")).toHaveStyle({ width: "80%" });
    expect(screen.queryByTestId("token-meter-detail")).toBeNull();
  });

  it("点开：阈值、缓存、累计与压缩情况", async () => {
    stream.messages = [ai(40000, 0), ai(60000, 30000)];
    stream.values = {
      context: {
        compaction_limits: { trigger_tokens: 120000, target_tokens: 60000 },
        running_summary: { summary: "s", summarized_ids: ["a", "b"] },
      },
    };
    render(<TokenMeter />);
    await userEvent.click(screen.getByRole("button"));
    const d = screen.getByTestId("token-meter-detail");
    expect(d).toHaveTextContent("压缩触发阈值120k");
    expect(d).toHaveTextContent("压缩目标60k");
    expect(d).toHaveTextContent("缓存命中（最近一次调用）50%");
    expect(d).toHaveTextContent("缓存命中（最近 20 次调用）30%");
    expect(d).toHaveTextContent("累计输入100k");
    expect(d).toHaveTextContent("模型调用次数2");
    expect(d).toHaveTextContent("摘要覆盖 2 条消息");
  });

  it("未报告 cache_read 时显示 缓存：不可统计 而非 0%", async () => {
    stream.messages = [
      {
        type: "ai",
        usage_metadata: { input_tokens: 25000, output_tokens: 50, total_tokens: 25050 },
      },
    ];
    stream.values = {
      context: {
        compaction_limits: {
          trigger_tokens: 150400,
          target_tokens: 84160,
          context_window: 256000,
        },
      },
    };
    render(<TokenMeter threadId="thread-1" />);
    expect(screen.getByRole("button")).toHaveTextContent("缓存：不可统计");
    expect(screen.getByTestId("token-meter")).toHaveAttribute("data-state", "ok");
    await userEvent.click(screen.getByRole("button"));
    const d = screen.getByTestId("token-meter-detail");
    expect(d).toHaveTextContent("模型上下文窗口256k");
    expect(d).toHaveTextContent("缓存命中（最近一次调用）不可统计");
    expect(d).toHaveTextContent("缓存命中（最近 20 次调用）不可统计");
  });
});
