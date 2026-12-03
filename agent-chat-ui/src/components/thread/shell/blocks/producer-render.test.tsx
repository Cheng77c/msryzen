/**
 * 生产者 → 渲染：**后端真工具产出的信封**，走前端真解析、真渲染（D104 验收）。
 *
 * 与 `renderBlock.test.tsx` 的差别就在信封是谁写的。那份测试里的载荷是手写的，
 * 手写的载荷证明渲染端没坏，证明不了**通道通着**——整条通道惰性了一个周期，正是
 * 因为「前端能渲染」与「后端会产出」各自为真，中间那一步没人验。
 *
 * 所以这里的两条链路都从 `scripts/ui_block_contract_probe.py` 起手：Python 子进程
 * 经 `build_agent_tools()` 拿到 `show_result`，真调 `op='show'`，把工具返回的信封
 * 原样交回来，再由 `getUiBlock()`（`tool-calls.tsx` 判分支用的就是它）解析、
 * `RenderBlock` 渲染。
 *
 * 第二条链路是错误到修正：故意写坏 props，后端返回可读的错误，**只用这条错误自己
 * 带回来的示例**再调一次，渲染出来。模型那一遍真跑（真模型自己选组件、拿到错误后
 * 重新查 schema）在 `/share/jubao/c2-logs/ui-blocks/realrun/`，那是一次性证据；
 * 这份是留在仓里能天天复跑的那一半。
 */
import { execFileSync } from "node:child_process";
import path from "node:path";

import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it } from "vitest";

import { getUiBlock } from "../../messages/tool-calls";
import { RenderBlock } from "./renderBlock";

afterEach(cleanup);

const REPO_ROOT = path.resolve(__dirname, "../../../../../..");
const PROBE = path.join(REPO_ROOT, "scripts", "ui_block_contract_probe.py");

const GOOD_MESSAGE = "q<=0.01 的 target PSM 共 12,483 条";
const BAD_MESSAGE = "这一轮识别到 1902 个 proteoform";

const CASES = [
  {
    component: "metric_grid",
    props: { metrics: [{ label: "target PSM", value: 12483 }] },
    message: GOOD_MESSAGE,
  },
  // 模型把数字直接塞进 callout.title、且漏了 intent —— 真模型第一次就这么写过。
  { component: "callout", props: { title: 1902 }, message: BAD_MESSAGE },
];

interface Verdict {
  ok: boolean;
  error_code: string | null;
  envelope: { ok: boolean; kind: string; message?: string; error_code?: string;
    data: Record<string, unknown> };
  retry?: { kind: string; message?: string; data: Record<string, unknown> };
}

let verdicts: Verdict[];

beforeAll(() => {
  let stdout: string;
  try {
    stdout = execFileSync("python3", [PROBE], {
      cwd: REPO_ROOT,
      encoding: "utf8",
      input: JSON.stringify(CASES),
      timeout: 180_000,
      maxBuffer: 64 * 1024 * 1024,
    });
  } catch (err) {
    throw new Error(`后端探针没跑起来：${PROBE}\n${(err as Error).message}`);
  }
  verdicts = JSON.parse(stdout).validation as Verdict[];
  if (!verdicts?.length) throw new Error("探针没有返回任何一次 show 的结果");
}, 240_000);

/** 工具结果在聊天流里就是这个形状（`ToolMessage.content` 是一串 JSON）。 */
function asToolMessage(envelope: unknown) {
  return {
    type: "tool" as const,
    content: JSON.stringify(envelope),
    tool_call_id: "call-1",
    name: "show_result",
  };
}

describe("真工具调用 → 渲染", () => {
  it("show_result 产的信封，聊天流认得出是 ui_block", () => {
    const block = getUiBlock(asToolMessage(verdicts[0].envelope) as never);
    expect(block).toBeDefined();
    expect(block!.message).toBe(GOOD_MESSAGE);
  });

  it("那份 data 交给 RenderBlock，渲染出的是目录里的组件而不是降级卡", () => {
    const block = getUiBlock(asToolMessage(verdicts[0].envelope) as never)!;
    render(<RenderBlock data={block.data} message={block.message} />);
    expect(screen.getByTestId("ui-block")).toHaveAttribute(
      "data-component", "metric_grid");
    expect(screen.getByText("12,483")).toBeInTheDocument();
    expect(screen.queryByTestId("block-fallback")).toBeNull();
  });
});

describe("错误 → 修正 → 渲染", () => {
  it("props 写坏时后端不产信封，而是把哪一项坏了告诉 agent", () => {
    const bad = verdicts[1];
    expect(bad.ok).toBe(false);
    expect(bad.envelope.error_code).toBe("UI_BLOCK_INVALID_PROPS");
    // 坏的那次**不进渲染分支**：前端连降级卡都不必出，因为根本没有 ui_block。
    expect(getUiBlock(asToolMessage(bad.envelope) as never)).toBeUndefined();
    expect(bad.envelope.message).toContain("/title");
    expect(bad.envelope.message).toContain("intent");
  });

  it("只拿那条错误自己带回的示例再调一次，就能渲染出来", () => {
    const retry = verdicts[1].retry;
    expect(retry, "错误里没有带回可用的示例").toBeDefined();
    const block = getUiBlock(asToolMessage(retry) as never);
    expect(block).toBeDefined();
    render(<RenderBlock data={block!.data} message={block!.message} />);
    expect(screen.getByTestId("ui-block")).toHaveAttribute(
      "data-component", "callout");
    expect(screen.queryByTestId("block-fallback")).toBeNull();
    // 纯文本兜底一路没丢：坏的那次与修好的那次是同一句 message。
    expect(block!.message).toBe(BAD_MESSAGE);
  });
});
