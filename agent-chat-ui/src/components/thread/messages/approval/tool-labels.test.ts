import { afterEach, describe, expect, it, vi } from "vitest";

import type { JobNodeState } from "@/providers/Stream";
import { getJobTitle } from "@/components/thread/jobs-panel/utils";
import {
  loadRegistry,
  resetToolRegistry,
  type RegistryTool,
} from "@/lib/tool-registry/registry";
import { translate, type Translator } from "@/i18n";
import { formatToolLabel } from "./tool-labels";

// 词典的键集合由 i18n 自己的测试盯着；这里只要一个中文翻译函数。
const t: Translator = (key, params) => translate("zh", key, params);

function tool(name: string, label: string): RegistryTool {
  return {
    name, label, summary: "", family: ["bottom-up"], version: "1",
    origin: "workspace", available: true, unavailable_reason: null,
    multi_parent: "single", inputs: [], outputs: [],
  };
}

async function seedRegistry(tools: RegistryTool[]): Promise<void> {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) =>
    /\/api\/tools(\?|$)/.test(String(input))
      ? ({ ok: true, json: async () => ({ rev: "r1", tools, invalid: [] }) } as Response)
      : ({ ok: false, status: 404 } as Response)));
  await loadRegistry("t1");
}

const job = (t: string) => ({ tool: t }) as JobNodeState;

describe("tool labels", () => {
  afterEach(() => {
    resetToolRegistry();
    vi.unstubAllGlobals();
  });

  it("falls back to raw tool id when registry is empty (no static tool label table)", () => {
    expect(formatToolLabel("topfd", t)).toBe("topfd");
    expect(formatToolLabel("msconvert", t)).toBe("msconvert");
    expect(formatToolLabel("start_autosearch", t)).toBe("AutoSearch");
    expect(formatToolLabel("ws-demo", t)).toBe("ws-demo");
    expect(formatToolLabel(null, t)).toBe("tool");
    expect(getJobTitle(job("toppic"))).toBe("toppic");
    expect(getJobTitle(job("ws-demo"))).toBe("ws-demo");
  });

  it("reads display names exclusively from /api/tools registry labels (case-insensitive)", async () => {
    await seedRegistry([
      tool("ws-demo", "WS Demo"),
      tool("topfd", "TopFD"),
      tool("toppic", "TopPIC"),
      tool("msconvert", "MSConvert"),
      tool("flashdeconv", "FlashDeconv"),
    ]);
    expect(formatToolLabel("ws-demo", t)).toBe("WS Demo");
    expect(getJobTitle(job("ws-demo"))).toBe("WS Demo");
    expect(formatToolLabel("topfd", t)).toBe("TopFD");
    expect(getJobTitle(job("topfd"))).toBe("TopFD");
    expect(getJobTitle(job("TopPIC"))).toBe("TopPIC");
    expect(formatToolLabel("msconvert", t)).toBe("MSConvert");
    expect(formatToolLabel("flashdeconv", t)).toBe("FlashDeconv");
  });
});
