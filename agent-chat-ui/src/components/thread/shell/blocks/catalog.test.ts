/**
 * 组件目录的漂移测试。
 *
 * **与设计稿 §5.4 的差别，照实说：** 设计稿要的是「后端技能卡 / 提示词里写给
 * agent 的组件清单，与前端 `catalog.ts` 的 id 集合必须一致」。本轨道实测，
 * 全仓（前后端）`ui_block` 零命中——**后端此刻没有任何一处产生 `ui_block`，也
 * 就没有一份可比对的组件清单**。没有对面就构不成漂移，所以这份测试只能盯目录
 * **自洽**：id 集合、类型映射、schema 与组件三者不许缺一角。等后端那份清单落
 * 地，把它 import 进来加一条 `toEqual` 即可——`BLOCK_COMPONENT_IDS` 就是为这
 * 件事导出的。
 */
import { describe, expect, it } from "vitest";

import {
  BLOCK_CATALOG,
  BLOCK_COMPONENT_IDS,
  BLOCK_VERSION,
  isBlockComponentId,
  schemaFor,
  validateBlockProps,
  type BlockComponentId,
} from "./catalog";

/** 设计稿 §5.3 的八个 + D57 的 `viewer_link`。改这张表要先改设计稿。 */
const EXPECTED_IDS: BlockComponentId[] = [
  "bar_chart",
  "callout",
  "comparison",
  "file_list",
  "key_values",
  "line_chart",
  "metric_grid",
  "table",
  "tool_setup_card",
  "viewer_link",
];

describe("组件目录", () => {
  it("第一版就是设计稿 §5.3 的八个加 D57 的 viewer_link", () => {
    expect(BLOCK_COMPONENT_IDS).toEqual(EXPECTED_IDS);
  });

  it("每条记录的 id 与它在表里的键一致——查表查错人是这里最容易犯的错", () => {
    for (const [key, def] of Object.entries(BLOCK_CATALOG)) {
      expect(def.id).toBe(key);
    }
  });

  it("每个 id 都有组件、有能编译的 schema、有一句用途说明", () => {
    for (const id of BLOCK_COMPONENT_IDS) {
      expect(BLOCK_CATALOG[id].component).toBeTypeOf("function");
      expect(BLOCK_CATALOG[id].purpose.length).toBeGreaterThan(0);
      expect(schemaFor(id)).toBeTypeOf("object");
      // 编译不过的 schema 在这里就会抛，而不是等到用户面前才降级。
      expect(() => validateBlockProps(id, {})).not.toThrow();
    }
  });

  it("不做 html / markdown_raw —— 聊天流里不给 agent 直接吐 HTML 的通道", () => {
    for (const forbidden of ["html", "markdown_raw", "iframe", "script"]) {
      expect(isBlockComponentId(forbidden)).toBe(false);
    }
  });

  it("isBlockComponentId 只认目录里的 id", () => {
    expect(isBlockComponentId("table")).toBe(true);
    expect(isBlockComponentId("tabel")).toBe(false);
    expect(isBlockComponentId(undefined)).toBe(false);
    // 原型链上的东西不算——`in` 判定会认 `toString`，所以这条不是多余的。
    expect(isBlockComponentId("toString")).toBe(false);
  });

  it("版本号是 1（信封里的 block_version 对得上）", () => {
    expect(BLOCK_VERSION).toBe(1);
  });
});

describe("props 校验", () => {
  it("合形的放行", () => {
    expect(
      validateBlockProps("metric_grid", {
        metrics: [{ label: "target PSM", value: 12483 }],
      }).ok,
    ).toBe(true);
    expect(
      validateBlockProps("callout", { intent: "warn", title: "q 值偏高" }).ok,
    ).toBe(true);
    expect(
      validateBlockProps("table", { columns: ["a"], rows: [[1], ["x"]] }).ok,
    ).toBe(true);
    expect(
      validateBlockProps("viewer_link", {
        url: "https://viewer.example/datasets/x",
        views: [{ id: "prsm", url: "https://viewer.example/x/prsm" }],
      }).ok,
    ).toBe(true);
    expect(
      validateBlockProps("tool_setup_card", {
        tools: ["msfragger"],
        modules: ["bottomup-open"],
        context: "Required for peptide identification.",
      }).ok,
    ).toBe(true);
    expect(validateBlockProps("tool_setup_card", {}).ok).toBe(true);
  });

  it("多出来的字段放行——后端比前端新是常态", () => {
    expect(
      validateBlockProps("callout", {
        intent: "info",
        title: "t",
        future_field: 1,
      }).ok,
    ).toBe(true);
  });

  it("缺必填 / 类型不对要拦住，并说得出是哪一项", () => {
    const missing = validateBlockProps("callout", { title: "没有 intent" });
    expect(missing.ok).toBe(false);
    expect(missing.errors.join(" ")).toContain("intent");

    const wrongType = validateBlockProps("metric_grid", { metrics: "一堆" });
    expect(wrongType.ok).toBe(false);
    expect(wrongType.errors.length).toBeGreaterThan(0);

    expect(validateBlockProps("callout", { intent: "explode", title: "t" }).ok).toBe(
      false,
    );
    expect(validateBlockProps("table", { columns: ["a"] }).ok).toBe(false);
    expect(validateBlockProps("bar_chart", { series: [{ name: "a" }] }).ok).toBe(
      false,
    );
    expect(validateBlockProps("tool_setup_card", { tools: "msfragger" }).ok).toBe(false);
    expect(validateBlockProps("tool_setup_card", { tools: [123] }).ok).toBe(false);
    expect(validateBlockProps("tool_setup_card", { modules: 1 }).ok).toBe(false);
    expect(validateBlockProps("tool_setup_card", { context: true }).ok).toBe(false);
  });

  it("空对象过不了有必填项的组件", () => {
    for (const id of BLOCK_COMPONENT_IDS) {
      const verdict = validateBlockProps(id, {});
      // Only viewer_link and tool_setup_card have all-optional properties.
      expect(verdict.ok).toBe(id === "viewer_link" || id === "tool_setup_card");
    }
  });
});
