/** 上下文用量表：摘要 ⊕ 直播尾部 与 全量旧计算 对拍（渲染出的收起行与详情逐字相同）。 */
import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { normalizeDigest } from "@/lib/thread-digest";

import { TokenMeter } from "./TokenMeter";

const stream = vi.hoisted(() => ({
  messages: [] as unknown[],
  values: {} as Record<string, unknown>,
  threadDigest: null as unknown,
}));
vi.mock("@/providers/Stream", () => ({ useStreamContext: () => stream }));

const ai = (id: string, input: number, cached: number, output = 100) => ({
  id,
  type: "ai",
  usage_metadata: {
    input_tokens: input,
    output_tokens: output,
    total_tokens: input + output,
    input_token_details: { cache_read: cached },
  },
});
const all = Array.from({ length: 30 }, (_, i) => ai(`a${i}`, 3000 + i * 1000, i * 400, 50 + i));

async function shown(): Promise<string> {
  cleanup();
  render(<TokenMeter />);
  await userEvent.click(screen.getByRole("button"));
  return screen.getByTestId("token-meter").textContent ?? "";
}

afterEach(cleanup);

describe("TokenMeter 对拍", () => {
  it("摘要覆盖前 22 条，直播是尾部 / 重叠 / 全量，显示与全量旧计算相同", async () => {
    stream.threadDigest = null;
    stream.messages = all;
    const expected = await shown();
    expect(expected).toContain("模型调用次数30");

    const prefix = all.slice(0, 22);
    const calls = prefix.map((m) => ({
      input: m.usage_metadata.input_tokens,
      cached: m.usage_metadata.input_token_details.cache_read,
      output: m.usage_metadata.output_tokens,
    }));
    const sum = (k: "input" | "cached" | "output") => calls.reduce((s, c) => s + c[k], 0);
    stream.threadDigest = normalizeDigest({
      total: 22,
      last_message_id: "a21",
      token: {
        latest: calls[calls.length - 1],
        recent: calls.slice(-20),
        totals: { input: sum("input"), cached: sum("cached"), output: sum("output") },
        calls: calls.length,
        cache_supported: true,
      },
    });
    for (const live of [all.slice(21), all.slice(15), all]) {
      stream.messages = live;
      expect(await shown()).toBe(expected);
    }
  });
});
