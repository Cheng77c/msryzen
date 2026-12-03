import { describe, expect, it } from "vitest";

import { samePath } from "./useFileTree";

// cx 首轮审查列出的 Windows 变体：大小写、尾斜杠、`\\?\` 前缀，以及不该相等的情形。
describe("samePath", () => {
  it.each([
    ["C:\\Data\\Run1.D", "c:/data/run1.d"],
    ["C:/data/run1.d/", "C:/data/run1.d"],
    ["C:\\data\\run1.d\\", "c:/data/run1.d"],
    ["\\\\?\\C:\\data\\run1.d", "C:/data/run1.d"],
    ["\\\\?\\c:\\Data\\Run1.d\\", "C:/data/run1.d"],
    ["\\\\?\\UNC\\srv\\share\\x.d", "//SRV/share/x.d"],
    ["/ws/a//b/", "/ws/a/b"],
  ])("%s 与 %s 是同一路径", (a, b) => {
    expect(samePath(a, b)).toBe(true);
  });

  it.each([
    ["/ws/Run.d", "/ws/run.d"], // POSIX 区分大小写
    ["C:/data/run1.d", "C:/data/run1.d2"],
    ["C:/data/run1.d", "D:/data/run1.d"],
    ["C:/data/run1.d", "C:/data"],
    ["/", "/ws"],
  ])("%s 与 %s 不是同一路径", (a, b) => {
    expect(samePath(a, b)).toBe(false);
  });

  it("null 不等于任何路径", () => {
    expect(samePath(null, "/a")).toBe(false);
  });
});
