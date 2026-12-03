import { describe, expect, it } from "vitest";
import { filesArtifactsEn, filesArtifactsZh } from "./files-artifacts";

const params = (s: string) =>
  [...s.matchAll(/\{(\w+)/g)].map((m) => m[1]).sort().join(",");

describe("文件页签与产物查看器词典", () => {
  it("zh 与 en 键集合相等、无空值、占位参数一致", () => {
    const zk = Object.keys(filesArtifactsZh).sort();
    expect(Object.keys(filesArtifactsEn).sort()).toEqual(zk);
    for (const k of zk) {
      const z = (filesArtifactsZh as Record<string, string>)[k];
      const e = (filesArtifactsEn as Record<string, string>)[k];
      expect(z, k).not.toBe("");
      expect(e, k).not.toBe("");
      expect(new Set(params(e).split(",")), k).toEqual(new Set(params(z).split(",")));
    }
  });

  it("中文文案不对读者称「你/您」", () => {
    for (const v of Object.values(filesArtifactsZh)) expect(v).not.toMatch(/[你您]/);
  });
});
