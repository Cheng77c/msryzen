// A refused submit names a code (`[INPUT_TRUNCATED] …`); the user reads a
// written explanation with the original path and numbers kept beside it.
import { describe, expect, it } from "vitest";

import { workbenchPaletteZh } from "@/i18n/workbench-palette";

import { baseName, describeBadFile, describeRefusal, splitIssues, uncoveredIssues } from "./submit-refusal";

const wp = (key: keyof typeof workbenchPaletteZh, params?: Record<string, string | number>) =>
  workbenchPaletteZh[key].replace(/\{(\w+)\}/g, (_, k) => String(params?.[k]));

describe("describeRefusal", () => {
  it.each([
    ["INPUT_NOT_FOUND", "输入文件不存在"],
    ["INPUT_EMPTY", "输入文件为空"],
    ["INPUT_TRUNCATED", "输入文件不完整"],
    ["INPUT_UNREADABLE", "输入文件无法读取"],
    ["DISK_LOW", "磁盘剩余空间不足"],
    ["DISK_PROBE_FAILED", "输出目录所在磁盘写入检测未通过"],
    ["TOOL_UNAVAILABLE", "所用工具在本机不可用"],
    ["PATH_TOO_LONG", "输出文件路径过长"],
  ])("explains %s in writing and keeps the original detail", (code, title) => {
    const out = describeRefusal(`[${code}] /data/a b/x.mzML: 1.5 GB of 2.0 GB`, wp);
    expect(out).toContain(title);
    expect(out).toContain("/data/a b/x.mzML: 1.5 GB of 2.0 GB");
    expect(out).not.toContain(`[${code}]`);
  });

  it("splits a message that carries several refusals and drops the backend's lead-in", () => {
    const out = describeRefusal(
      "run refused before it started: [INPUT_TRUNCATED] /d/a.mzML ends mid-spectrum; [DISK_LOW] need about 3 GB, only 1 GB left",
      wp,
    );
    expect(out).toContain("输入文件不完整：/d/a.mzML ends mid-spectrum");
    expect(out).toContain("磁盘剩余空间不足：need about 3 GB, only 1 GB left");
    expect(out).not.toContain("run refused before it started");
  });

  it("leaves a message that has no code and no backend lead-in exactly as it came", () => {
    expect(describeRefusal("step B 的上游尚无已完成产物", wp)).toBe("step B 的上游尚无已完成产物");
  });

  it("an unknown code is written as a plain refusal, without its code or the backend's English lead-in", () => {
    expect(describeRefusal("[SOMETHING_ELSE] kept", wp)).toBe("检查项未通过：kept");
    expect(describeRefusal("run refused before it started: [SOMETHING_ELSE] kept", wp)).toBe("检查项未通过：kept");
    expect(describeRefusal("run refused before it started: no reason given", wp)).toBe("检查项未通过：no reason given");
    // a known code beside an unknown one: the known one is explained, the other is plain
    const both = describeRefusal("run refused before it started: [DISK_LOW] 1 GB left; [SOMETHING_ELSE] kept", wp);
    expect(both).toBe("磁盘剩余空间不足：1 GB left；检查项未通过：kept");
  });

  it("the plain refusal does not repeat the 提交 that the toast's own 提交失败 already says", () => {
    expect(workbenchPaletteZh["wbPal.refuse.OTHER"]).not.toMatch(/提交|失败/);
  });

  it.each([
    ["PARAM_EXTRA_CONFLICT", "额外参数与已声明的参数冲突"],
    ["PARAM_RECORD_DEGRADED", "参数记录不完整"],
  ])("has its own written explanation for %s", (code, title) => {
    const out = describeRefusal(`run refused before it started: [${code}] digest_mass_range = 500`, wp);
    expect(out).toBe(`${title}：digest_mass_range = 500`);
  });
});

describe("bad files (E6)", () => {
  it("takes the file name off a Windows or POSIX path", () => {
    expect(baseName("/data/run 1/x.mzML")).toBe("x.mzML");
    expect(baseName("D:\\数据\\样本 1\\x.mzML")).toBe("x.mzML");
    expect(baseName("x.mzML")).toBe("x.mzML");
  });

  it("splits a message into its coded issues", () => {
    expect(splitIssues("[INPUT_EMPTY] /d/a.mzML 为空; [DISK_LOW] 剩余 1 GB")).toEqual([
      { code: "INPUT_EMPTY", detail: "/d/a.mzML 为空" },
      { code: "DISK_LOW", detail: "剩余 1 GB" },
    ]);
    expect(splitIssues("no code here")).toEqual([]);
  });

  it("writes a file's reasons in words, with its own path replaced by its name", () => {
    const out = describeBadFile(
      "[INPUT_EMPTY] /d/s/a.mzML 为空; [INPUT_TRUNCATED] /d/s/a.mzML 只有 1.5 GB / 2.0 GB",
      "/d/s/a.mzML", wp,
    );
    expect(out).toContain("输入文件为空");
    expect(out).toContain("输入文件不完整");
    expect(out).not.toContain("/d/s/");
    expect(out).toContain("a.mzML");
  });

  it("an issue the file list already names is covered; one about something else is not", () => {
    const bad = [{ path: "/d/a.mzML", reason: "[INPUT_EMPTY] /d/a.mzML 为空" }];
    const issues = splitIssues(
      "[INPUT_EMPTY] /d/a.mzML 为空; [DISK_LOW] 剩余 1 GB 其余文件已通过检查，去掉上面列出的文件后可以重新提交。",
    );
    expect(uncoveredIssues(issues, bad).map((i) => i.code)).toEqual(["DISK_LOW"]);
    // The same code about another file is not covered by this one.
    expect(uncoveredIssues(splitIssues("[INPUT_EMPTY] /d/b.mzML 为空"), bad)).toHaveLength(1);
  });
});
