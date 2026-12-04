/**
 * 长尾结果的**预批准组件目录**（设计稿 §5）。
 *
 * agent 不能自带前端代码，只能从这张表里**指名**一个组件，再把数据交给它。
 * 目录是唯一真源：新增一个组件 = 这里加一条（id + schema + 组件），别处不改。
 *
 * 三条硬规则（设计稿 §5.2，逐条落在 `renderBlock.tsx` 里）：
 *  1. 查不到 id 或 props 校验不过 → **不抛异常**，渲染降级卡 + 可折叠原始 JSON；
 *  2. 信封的 `message` 始终是纯文本兜底，用于聊天摘要与无障碍朗读；
 *  3. **不做 `html` / `markdown_raw`**——聊天流里不给 agent 直接吐 HTML 的通道。
 *
 * **props 用 ajv 校验**，与参数表单同一套机制（`panels/base/lib/validators.ts`
 * 已在用 ajv 2020）。schema 写得偏松（多余字段放行），因为后端比前端新是常态；
 * 但必填项与类型一律卡死，否则组件里就得到处写 `?.`。
 */
import Ajv2020 from "ajv/dist/2020.js";
import type { ValidateFunction } from "ajv";

import {
  BarChartBlock,
  LineChartBlock,
} from "./components/charts";
import {
  CalloutBlock,
  ComparisonBlock,
  KeyValuesBlock,
  MetricGridBlock,
} from "./components/primitives";
import { FileListBlock, TableBlock } from "./components/tables";
import { ToolSetupCard, type ToolSetupCardProps } from "./components/ToolSetupCard";
import { ViewerLinkBlock } from "./components/viewer-link";

export type { ToolSetupCardProps };

/** 信封里 `data.block_version` 的当前值。后端发了更大的版本就走降级卡。 */
export const BLOCK_VERSION = 1;

export type BlockIntent = "info" | "warn" | "error" | "success";

export interface KeyValuesProps {
  items: Array<{ label: string; value: string | number; hint?: string }>;
}

export interface MetricGridProps {
  metrics: Array<{
    label: string;
    value: string | number;
    unit?: string;
    delta?: string;
    intent?: BlockIntent;
  }>;
}

export interface TableProps {
  columns: string[];
  rows: Array<Array<string | number>>;
  caption?: string;
  max_rows?: number;
}

export interface ChartProps {
  series: Array<{
    name: string;
    points: Array<{ x: string | number; y: number }>;
  }>;
  x_label?: string;
  y_label?: string;
}

export interface ComparisonProps {
  left: { title: string; items: Array<{ label: string; value: string | number }> };
  right: { title: string; items: Array<{ label: string; value: string | number }> };
}

export interface FileListProps {
  files: Array<{ path: string; bytes?: number; type?: string }>;
}

export interface CalloutProps {
  intent: BlockIntent;
  title: string;
  body?: string;
}

/**
 * D57：viz-b 的工具结果形状。字段照 `service/viewer_client.py` 的
 * `summarize()` / `views_for()` 核过（`{slug, url, name, counts, views}`，
 * 视图项 `{id, title, url, partial?}`）。
 */
export interface ViewerLinkProps {
  url?: string;
  name?: string;
  counts?: Record<string, string | number>;
  views?: Array<{ id: string; title?: string; url: string; partial?: boolean }>;
}

export interface BlockPropsMap {
  key_values: KeyValuesProps;
  metric_grid: MetricGridProps;
  table: TableProps;
  bar_chart: ChartProps;
  line_chart: ChartProps;
  comparison: ComparisonProps;
  file_list: FileListProps;
  callout: CalloutProps;
  viewer_link: ViewerLinkProps;
  tool_setup_card: ToolSetupCardProps;
}

export type BlockComponentId = keyof BlockPropsMap;

// ── schema 片段 ─────────────────────────────────────────────────────────────

const SCALAR = { type: ["string", "number"] } as const;
const INTENT = { enum: ["info", "warn", "error", "success"] } as const;

const LABELLED_VALUE = {
  type: "object",
  properties: { label: { type: "string" }, value: SCALAR, hint: { type: "string" } },
  required: ["label", "value"],
} as const;

const SIDE = {
  type: "object",
  properties: {
    title: { type: "string" },
    items: { type: "array", items: LABELLED_VALUE },
  },
  required: ["title", "items"],
} as const;

const CHART_SCHEMA = {
  type: "object",
  properties: {
    series: {
      type: "array",
      items: {
        type: "object",
        properties: {
          name: { type: "string" },
          points: {
            type: "array",
            items: {
              type: "object",
              properties: { x: SCALAR, y: { type: "number" } },
              required: ["x", "y"],
            },
          },
        },
        required: ["name", "points"],
      },
    },
    x_label: { type: "string" },
    y_label: { type: "string" },
  },
  required: ["series"],
} as const;

const SCHEMAS: Record<BlockComponentId, object> = {
  key_values: {
    type: "object",
    properties: { items: { type: "array", items: LABELLED_VALUE } },
    required: ["items"],
  },
  metric_grid: {
    type: "object",
    properties: {
      metrics: {
        type: "array",
        items: {
          type: "object",
          properties: {
            label: { type: "string" },
            value: SCALAR,
            unit: { type: "string" },
            delta: { type: "string" },
            intent: INTENT,
          },
          required: ["label", "value"],
        },
      },
    },
    required: ["metrics"],
  },
  table: {
    type: "object",
    properties: {
      columns: { type: "array", items: { type: "string" } },
      rows: { type: "array", items: { type: "array", items: SCALAR } },
      caption: { type: "string" },
      max_rows: { type: "integer", minimum: 1 },
    },
    required: ["columns", "rows"],
  },
  bar_chart: CHART_SCHEMA,
  line_chart: CHART_SCHEMA,
  comparison: {
    type: "object",
    properties: { left: SIDE, right: SIDE },
    required: ["left", "right"],
  },
  file_list: {
    type: "object",
    properties: {
      files: {
        type: "array",
        items: {
          type: "object",
          properties: {
            path: { type: "string" },
            bytes: { type: "number" },
            type: { type: "string" },
          },
          required: ["path"],
        },
      },
    },
    required: ["files"],
  },
  callout: {
    type: "object",
    properties: {
      intent: INTENT,
      title: { type: "string" },
      body: { type: "string" },
    },
    required: ["intent", "title"],
  },
  viewer_link: {
    type: "object",
    properties: {
      url: { type: "string" },
      name: { type: "string" },
      counts: { type: "object", additionalProperties: SCALAR },
      views: {
        type: "array",
        items: {
          type: "object",
          properties: {
            id: { type: "string" },
            title: { type: "string" },
            url: { type: "string" },
            partial: { type: "boolean" },
          },
          required: ["id", "url"],
        },
      },
    },
  },
  tool_setup_card: {
    type: "object",
    properties: {
      tools: { type: "array", items: { type: "string" } },
      modules: { type: "array", items: { type: "string" } },
      context: { type: "string" },
    },
  },
};

// ── 目录 ────────────────────────────────────────────────────────────────────

export interface BlockDef<K extends BlockComponentId = BlockComponentId> {
  id: K;
  /**
   * 一句话说明这个组件是干什么的，**给后端写技能卡的人抄**，也给漂移测试读。
   * 它从不渲染，所以写英文——`i18n/drift.test.ts` 禁止 `src/**` 出现中文
   * 字面量，而给这行开一条白名单等于把「界面文案」的边界弄模糊。
   */
  purpose: string;
  component: React.ComponentType<BlockPropsMap[K]>;
}

/**
 * 第一版九条：设计稿 §5.3 的八个领域无关组件，加 D57 的 `viewer_link`。
 * 刻意做成领域无关——「报个数 / 列个表 / 画个趋势 / 下个结论」。
 */
export const BLOCK_CATALOG: { [K in BlockComponentId]: BlockDef<K> } = {
  key_values: { id: "key_values", purpose: "a list of label/value pairs", component: KeyValuesBlock },
  metric_grid: { id: "metric_grid", purpose: "a row of metric cards", component: MetricGridBlock },
  table: { id: "table", purpose: "a read-only table (sortable, row-capped)", component: TableBlock },
  bar_chart: { id: "bar_chart", purpose: "categorical comparison", component: BarChartBlock },
  line_chart: { id: "line_chart", purpose: "a trend or curve", component: LineChartBlock },
  comparison: { id: "comparison", purpose: "two result sets side by side", component: ComparisonBlock },
  file_list: { id: "file_list", purpose: "a list of output files", component: FileListBlock },
  callout: { id: "callout", purpose: "a note, warning or conclusion", component: CalloutBlock },
  viewer_link: { id: "viewer_link", purpose: "a viewer dataset and the views it can open", component: ViewerLinkBlock },
  tool_setup_card: {
    id: "tool_setup_card",
    purpose: "an interactive tool setup card for missing analysis tools or modules",
    component: ToolSetupCard,
  },
};

/** 目录里所有组件 id。漂移测试与后端技能卡都以它为准。 */
export const BLOCK_COMPONENT_IDS = Object.keys(BLOCK_CATALOG).sort() as BlockComponentId[];

export function isBlockComponentId(value: unknown): value is BlockComponentId {
  // 必须是自有属性：`in` 会连原型链一起认，于是 agent 传 `toString` /
  // `constructor` 也能过关，随后查表拿到的是个函数而不是组件记录。
  return (
    typeof value === "string" &&
    Object.prototype.hasOwnProperty.call(BLOCK_CATALOG, value)
  );
}

// ── props 校验 ──────────────────────────────────────────────────────────────

// `strict: false` 与参数校验器同一档：schema 里多写的关键字不该让整条渲染路径
// 失效。`allErrors` 开着是为了降级卡能把所有毛病一次说清。
const ajv = new Ajv2020({ strict: false, allErrors: true, allowUnionTypes: true });

const VALIDATORS = new Map<BlockComponentId, ValidateFunction>();

function validatorFor(id: BlockComponentId): ValidateFunction {
  let validate = VALIDATORS.get(id);
  if (!validate) {
    validate = ajv.compile(SCHEMAS[id]);
    VALIDATORS.set(id, validate);
  }
  return validate;
}

export interface BlockValidation {
  ok: boolean;
  /** 人读得懂的失败原因，形如 `/items/0/value: must be string,number`。 */
  errors: string[];
}

export function validateBlockProps(
  id: BlockComponentId,
  props: unknown,
): BlockValidation {
  const validate = validatorFor(id);
  const ok = validate(props) as boolean;
  if (ok) return { ok: true, errors: [] };
  const errors = (validate.errors ?? []).map(
    (err) => `${err.instancePath || "/"}: ${err.message ?? "invalid"}`,
  );
  return { ok: false, errors };
}

/** 只给测试用：确认每个 id 都有一份能编译的 schema。 */
export function schemaFor(id: BlockComponentId): object {
  return SCHEMAS[id];
}
