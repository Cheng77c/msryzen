import { describe, expect, it } from "vitest";
import { autosearchEn, autosearchZh } from "./autosearch";
import { stopLabel } from "@/components/thread/sweeps-panel/run/format";

const params = (s: string) =>
  [...s.matchAll(/\{(\w+)/g)].map((m) => m[1]).sort().join(",");

describe("AutoSearch 详情页词典", () => {
  it("zh 与 en 键集合相等、无空值、占位参数一致", () => {
    const zk = Object.keys(autosearchZh).sort();
    expect(Object.keys(autosearchEn).sort()).toEqual(zk);
    for (const k of zk) {
      const z = (autosearchZh as Record<string, string>)[k];
      const e = (autosearchEn as Record<string, string>)[k];
      expect(z, k).not.toBe("");
      expect(e, k).not.toBe("");
      expect(new Set(params(e).split(",")), k).toEqual(new Set(params(z).split(",")));
    }
  });

  it("未验证的结论与按要求收尾有专属文案", () => {
    for (const d of [autosearchZh, autosearchEn] as Record<string, string>[]) {
      expect(d["as.decision.unverified"]).toBeTruthy();
      expect(d["as.stop.finish_requested"]).toBeTruthy();
    }
    const as = ((k: string) => (autosearchZh as Record<string, string>)[k]) as never;
    expect(stopLabel(as, "finish_requested")).toBe("按要求提前收尾");
  });
});
