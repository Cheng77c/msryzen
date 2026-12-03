import { describe, expect, it } from "vitest";

import {
  applyPendingCheckpointOverride,
  withDurableRun,
  withUiLang,
} from "./stream-submit";

describe("withDurableRun", () => {
  it("审批 resume 这类没带选项的提交，断开后也不取消", () => {
    const options = { command: { resume: { approved: true, approval_id: "a1" } } };
    expect(withDurableRun(options)).toEqual({
      command: { resume: { approved: true, approval_id: "a1" } },
      streamResumable: true,
      onDisconnect: "continue",
    });
    // 不改动传入对象。
    expect(options).toEqual({ command: { resume: { approved: true, approval_id: "a1" } } });
  });

  it("没有 options 时同样生效", () => {
    expect(withDurableRun(undefined)).toEqual({
      streamResumable: true,
      onDisconnect: "continue",
    });
  });

  it("调用方显式给的值原样保留", () => {
    expect(
      withDurableRun({ streamResumable: false, onDisconnect: "cancel" as const }),
    ).toEqual({ streamResumable: false, onDisconnect: "cancel" });
  });
});

describe("withUiLang", () => {
  it("没有 options 时也带上 configurable.ui_lang", () => {
    expect(withUiLang(undefined, "en")).toEqual({
      config: { configurable: { ui_lang: "en" } },
    });
  });

  it("保留调用方已有的 config、configurable 与其他选项", () => {
    const options = {
      streamMode: ["values"],
      checkpoint: { checkpoint_id: "c1", checkpoint_ns: "" },
      config: { recursion_limit: 50, configurable: { model: "x" } },
    };
    const out = withUiLang(options, "zh");
    expect(out).toEqual({
      streamMode: ["values"],
      checkpoint: { checkpoint_id: "c1", checkpoint_ns: "" },
      config: { recursion_limit: 50, configurable: { model: "x", ui_lang: "zh" } },
    });
    // 不改动传入对象：同一份 options 下次换语言再提交不会串值。
    expect(options.config.configurable).toEqual({ model: "x" });
  });

  it("切换语言后，下一次提交用新值", () => {
    const options = { command: { resume: { approved: true } } };
    expect(withUiLang(options, "en").config).toEqual({
      configurable: { ui_lang: "en" },
    });
    expect(withUiLang(options, "zh").config).toEqual({
      configurable: { ui_lang: "zh" },
    });
  });

  it("与待用 checkpoint 覆盖叠加时两者都在", () => {
    const pending = { checkpoint_id: "p1", checkpoint_ns: "" };
    const out = withUiLang(
      applyPendingCheckpointOverride<{ checkpoint?: typeof pending | null; config?: unknown }>(
        undefined,
        pending,
      ),
      "en",
    );
    expect(out).toEqual({
      checkpoint: pending,
      config: { configurable: { ui_lang: "en" } },
    });
  });
});
