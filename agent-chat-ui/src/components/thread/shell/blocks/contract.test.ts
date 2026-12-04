/**
 * 跨端契约：**前端目录** 与 **agent 实际看得到的那份目录**（D104）。
 *
 * `catalog.test.ts` 的文件头写着：后端那时没有任何一处产生 `ui_block`，没有对面
 * 就构不成漂移，所以它只能盯前端自洽。对面现在有了（`show_result`），这份测试
 * 是设计稿 §5.4 要的那条真两端对照。
 *
 * **两侧取值都走各自的生产路径，谁也不读谁：**
 *  - 前端：直接 import `BLOCK_CATALOG` / `BLOCK_COMPONENT_IDS` / `schemaFor`
 *    ——不拿正则去扫 TS 文件（会扫到类型、注释和测试样本）；
 *  - Backend: spawn a Python subprocess, get the tool via `build_agent_tools()`,
 *    read its final description, and call its real `describe` / `show` ops.
 *
 * 所以这里**没有** `EXPECTED_IDS`：两侧各自报数，对不上就红。从任何一侧生成另一
 * 侧、或两侧 import 同一份常量，测出来的都是「它自己等于它自己」。
 *
 * Python 起不来、JSON 解析不了、目录缺失，一律抛错。**不跳过、不退回前端集合**
 * ——那会让「后端没装好」和「后端与前端一致」在这份报告里长成同一个样子。
 */
import { execFileSync } from "node:child_process";
import path from "node:path";

import { beforeAll, describe, expect, it } from "vitest";

import {
  BLOCK_COMPONENT_IDS,
  BLOCK_VERSION,
  schemaFor,
  validateBlockProps,
  type BlockComponentId,
} from "./catalog";

const REPO_ROOT = path.resolve(__dirname, "../../../../../..");
const PROBE = path.join(REPO_ROOT, "scripts", "ui_block_contract_probe.py");

/** description 里的组件行：`- <id>: <一句用途>`。 */
const CATALOG_LINE = /^- ([a-z_]+): (.+)$/gm;

/**
 * 人工选的校验用例。**只有输入是共用的，判定两侧各算各的**：ajv 在这边，
 * jsonschema 在那边，同一份 props 必须得出同一个结论。
 */
const CASES: Array<{ component: BlockComponentId; props: unknown; why: string }> = [
  { component: "metric_grid", props: { metrics: [{ label: "PrSM", value: 12483 }] },
    why: "最小合法" },
  { component: "metric_grid", props: { metrics: "一堆" },
    why: "数组写成了字符串" },
  { component: "callout", props: { intent: "info", title: "t", extra: 1 },
    why: "多出来的字段两边都该放行——后端比前端新是常态" },
  { component: "callout", props: { intent: "explode", title: "t" },
    why: "枚举外的取值" },
  { component: "callout", props: { title: "没有 intent" },
    why: "缺必填" },
  { component: "key_values", props: { items: [{ label: "开", value: true }] },
    why: "布尔不是 string|number —— Python 里 bool 是 int 的子类，这条专盯它" },
  { component: "table", props: { columns: ["a"], rows: [[1], ["x"]] },
    why: "数字与字符串混排的行" },
  { component: "table", props: { columns: ["a"], rows: [[{}]] },
    why: "单元格里塞了对象" },
  { component: "table", props: { columns: ["a"], rows: [], max_rows: 0 },
    why: "max_rows 有下界" },
  { component: "file_list", props: { files: [{ bytes: 10 }] },
    why: "缺 path" },
  { component: "bar_chart", props: { series: [{ name: "a" }] },
    why: "series 缺 points" },
  { component: "viewer_link", props: {},
    why: "viewer_link 全是可选字段，空对象两边都该放行" },
  { component: "tool_setup_card", props: {},
    why: "tool_setup_card optional fields allow an empty object on both sides" },
  { component: "tool_setup_card",
    props: { tools: ["msfragger"], modules: ["bottomup-open"], context: "Required for peptide search." },
    why: "tool_setup_card full valid props" },
  { component: "tool_setup_card", props: { tools: "msfragger" },
    why: "tool_setup_card tools must be an array" },
  { component: "tool_setup_card", props: { tools: [123] },
    why: "tool_setup_card tools items must be strings" },
  { component: "tool_setup_card", props: { modules: "bottomup-open" },
    why: "tool_setup_card modules must be an array" },
  { component: "tool_setup_card", props: { context: 42 },
    why: "tool_setup_card context must be a string" },
];

interface Probe {
  tool: string;
  description: string;
  catalog: { ok: boolean; kind: string; data: {
    block_version: number; count: number;
    components: Array<{ id: string; purpose: string }>;
  } };
  describe: Record<string, { ok: boolean; data: { schema: unknown; example: unknown;
    fields: Record<string, string> } }>;
  validation: Array<{ ok: boolean; error_code: string | null; paths: string[] }>;
}

let probe: Probe;
/** 后端目录响应里的 id，与 description 里的 id —— 两条不同的路。 */
let backendIds: string[];
let describedIds: string[];

beforeAll(() => {
  let stdout: string;
  try {
    stdout = execFileSync("python3", [PROBE], {
      cwd: REPO_ROOT,
      encoding: "utf8",
      input: JSON.stringify(CASES.map(({ component, props }) => ({ component, props }))),
      timeout: 180_000,
      maxBuffer: 64 * 1024 * 1024,
    });
  } catch (err) {
    throw new Error(
      `后端探针没跑起来：${PROBE}\n` +
        `这不是「跳过」的理由——跳过会让「后端没装好」与「两端一致」分不开。\n` +
        `${(err as Error).message}`,
    );
  }
  try {
    probe = JSON.parse(stdout) as Probe;
  } catch {
    throw new Error(`探针的 stdout 不是 JSON（前 400 字）：\n${stdout.slice(0, 400)}`);
  }
  if (!probe.catalog?.data?.components) {
    throw new Error(`后端没有返回组件目录：${JSON.stringify(probe).slice(0, 400)}`);
  }
  backendIds = probe.catalog.data.components.map((c) => c.id);
  describedIds = [...probe.description.matchAll(CATALOG_LINE)].map((m) => m[1]);
}, 240_000);

/** 两侧差集，写成人看得懂的一行。 */
function diff(mine: string[], theirs: string[]): { missing: string[]; extra: string[] } {
  return {
    missing: mine.filter((id) => !theirs.includes(id)).sort(),
    extra: theirs.filter((id) => !mine.includes(id)).sort(),
  };
}

describe("ui_block 跨端契约", () => {
  it("前端注册的 id ＝ 后端目录响应的 id", () => {
    expect(diff([...BLOCK_COMPONENT_IDS], backendIds)).toEqual({ missing: [], extra: [] });
  });

  it("后端目录响应的 id ＝ 它写在 description 里给 agent 看的那份", () => {
    // 清单只在 description 里 agent 才看得到（技能卡不是唯一入口，系统提示词净
    // 不增）。目录对得上而 description 少一条，那一条就等于不存在。
    expect(diff(backendIds, describedIds)).toEqual({ missing: [], extra: [] });
  });

  it("目录一条都不能被截断 —— 九项就是九项", () => {
    // find_tools 的 search 上限是 8。九个组件配一个八条的上限，第九个会安静消失。
    expect(backendIds).toHaveLength(BLOCK_COMPONENT_IDS.length);
    expect(probe.catalog.data.count).toBe(backendIds.length);
    expect(new Set(backendIds).size).toBe(backendIds.length);
  });

  it("description 里每个 id 都带一句用途，不是光秃秃一个名字", () => {
    const purposes = [...probe.description.matchAll(CATALOG_LINE)].map((m) => m[2]);
    expect(purposes).toHaveLength(describedIds.length);
    for (const purpose of purposes) expect(purpose.trim().length).toBeGreaterThan(10);
  });

  it("协议版本两端一致", () => {
    expect(probe.catalog.data.block_version).toBe(BLOCK_VERSION);
  });

  it.each(BLOCK_COMPONENT_IDS)("%s 的 schema 两端逐字一致", (id) => {
    const entry = probe.describe[id];
    expect(entry, `后端 describe 没有 ${id}`).toBeDefined();
    expect(entry.data.schema).toEqual(JSON.parse(JSON.stringify(schemaFor(id))));
  });

  it.each(BLOCK_COMPONENT_IDS)("%s 的详情带字段含义与最小合法示例", (id) => {
    const entry = probe.describe[id];
    expect(Object.keys(entry.data.fields).length).toBeGreaterThan(0);
    // 示例得真能过前端这边的校验 —— agent 照抄一份文档里的示例，不该被降级卡。
    expect(validateBlockProps(id, entry.data.example)).toEqual({ ok: true, errors: [] });
  });

  it.each(CASES.map((c, i) => [i, c.component, c.why] as const))(
    "同一份 props 两端判一样（#%i %s：%s）",
    (index, component) => {
      const frontend = validateBlockProps(component, CASES[index].props);
      const backend = probe.validation[index];
      expect(backend, "后端没有给出这条用例的判定").toBeDefined();
      expect(backend.ok).toBe(frontend.ok);
      if (!frontend.ok) {
        // 不比对文案（ajv 与 jsonschema 措辞本就不同），比对「指到了哪几个字段」：
        // 两边都说不合法却指着不同的地方，agent 按后端的提示改完仍会被前端降级。
        const frontendPaths = new Set(frontend.errors.map((e) => e.split(":")[0]));
        for (const p of backend.paths) expect(frontendPaths.has(p)).toBe(true);
      }
    },
  );
});
