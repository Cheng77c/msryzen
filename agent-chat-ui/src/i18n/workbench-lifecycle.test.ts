import { describe, expect, it } from "vitest";
import { workbenchLifecycleEn, workbenchLifecycleZh } from "./workbench-lifecycle";

const params = (s: string) =>
  [...s.matchAll(/\{(\w+)/g)].map((m) => m[1]).sort().join(",");

describe("工作台流程生命周期词典", () => {
  it("zh 与 en 键集合相等、无空值、占位参数一致", () => {
    const zk = Object.keys(workbenchLifecycleZh).sort();
    expect(Object.keys(workbenchLifecycleEn).sort()).toEqual(zk);
    for (const k of zk) {
      const z = (workbenchLifecycleZh as Record<string, string>)[k];
      const e = (workbenchLifecycleEn as Record<string, string>)[k];
      expect(z, k).not.toBe("");
      expect(e, k).not.toBe("");
      expect(new Set(params(e).split(",")), k).toEqual(new Set(params(z).split(",")));
    }
  });

  it("中文文案不对读者称「你/您」", () => {
    for (const v of Object.values(workbenchLifecycleZh)) expect(v).not.toMatch(/[你您]/);
  });
});
