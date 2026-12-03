import { describe, expect, it } from "vitest";
import { workbenchTabsEn, workbenchTabsZh } from "./workbench-tabs";

const params = (s: string) =>
  [...s.matchAll(/\{(\w+)/g)].map((m) => m[1]).sort().join(",");

describe("工作台图切换词典", () => {
  it("zh 与 en 键集合相等、无空值、占位参数一致", () => {
    const zk = Object.keys(workbenchTabsZh).sort();
    expect(Object.keys(workbenchTabsEn).sort()).toEqual(zk);
    for (const k of zk) {
      const z = (workbenchTabsZh as Record<string, string>)[k];
      const e = (workbenchTabsEn as Record<string, string>)[k];
      expect(z, k).not.toBe("");
      expect(e, k).not.toBe("");
      expect(new Set(params(e).split(",")), k).toEqual(new Set(params(z).split(",")));
    }
  });

  it("中文文案不对读者称「你/您」", () => {
    for (const v of Object.values(workbenchTabsZh)) expect(v).not.toMatch(/[你您]/);
  });

  it("P5-N2 表 A：库里记着运行中而没有任何步骤在跑时写「记录为运行中」，不写肯定句", () => {
    const zh = workbenchTabsZh as Record<string, string>;
    expect(zh["wbTabs.status.recorded"]).toBe("记录为运行中");
    for (const v of Object.values(workbenchTabsZh)) expect(v).not.toContain("正在运行");
  });
});
