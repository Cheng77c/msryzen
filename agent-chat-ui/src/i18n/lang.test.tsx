// 语言机制本身：默认中文、localStorage 记住选择、切换改 <html lang>、
// 没有 Provider 也能用（单测渲染单个组件时就是这种情形）。
import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it } from "vitest";

import { LanguageSelect } from "@/components/settings/language-switch";
import { LANG_STORAGE_KEY, LangProvider, translate, useT } from "./index";

function Probe() {
  const t = useT();
  return <span data-testid="probe">{t("settings.title")}</span>;
}

afterEach(() => {
  cleanup();
  window.localStorage.clear();
});

describe("LangProvider", () => {
  it("默认中文", () => {
    render(
      <LangProvider>
        <Probe />
      </LangProvider>,
    );
    expect(screen.getByTestId("probe")).toHaveTextContent("设置");
    expect(document.documentElement.lang).toBe("zh-CN");
  });

  it("没有 Provider 时回落到中文", () => {
    render(<Probe />);
    expect(screen.getByTestId("probe")).toHaveTextContent("设置");
  });

  it("设置 → 外观里的下拉切到英文，并写进 localStorage 与 <html lang>", async () => {
    const user = userEvent.setup();
    render(
      <LangProvider>
        <LanguageSelect />
        <Probe />
      </LangProvider>,
    );
    await user.selectOptions(screen.getByTestId("lang-select"), "en");
    expect(screen.getByTestId("probe")).toHaveTextContent("Settings");
    expect(window.localStorage.getItem(LANG_STORAGE_KEY)).toBe("en");
    expect(document.documentElement.lang).toBe("en");
  });

  it("下拉切换，且启动时读回存下的语言", async () => {
    const user = userEvent.setup();
    const first = render(
      <LangProvider>
        <LanguageSelect />
        <Probe />
      </LangProvider>,
    );
    await user.selectOptions(screen.getByTestId("lang-select"), "en");
    expect(screen.getByTestId("probe")).toHaveTextContent("Settings");
    first.unmount();

    render(
      <LangProvider>
        <Probe />
      </LangProvider>,
    );
    expect(screen.getByTestId("probe")).toHaveTextContent("Settings");
  });
});

describe("translate", () => {
  it("按 {name} 占位插值，缺参数就把占位原样留着", () => {
    expect(translate("zh", "lang.zh")).toBe("中文");
    expect(translate("en", "lang.zh")).toBe("中文");
  });
});

// B26：画布页眉在只有一步时写成 "1 steps"。英文按数量选单复数，中文不变。
describe("英文单复数", () => {
  it("画布页眉两个计数各自选形（B26 的原始现象）", () => {
    expect(translate("en", "workbench.graphSize", { steps: 1, edges: 0 })).toBe(
      "1 step · 0 edges",
    );
    expect(translate("en", "workbench.graphSize", { steps: 3, edges: 1 })).toBe(
      "3 steps · 1 edge",
    );
  });

  it("带计数的其余英文键也选形", () => {
    expect(translate("en", "template.stepCount", { count: 1 })).toBe("1 step");
    expect(translate("en", "template.stepCount", { count: 4 })).toBe("4 steps");
    expect(translate("en", "approval.paramCount", { count: 1 })).toBe(
      "1 parameter",
    );
    expect(
      translate("en", "approval.title.runWorkflowWithCount", { count: 1 }),
    ).toBe("Run the workflow · 1 step");
    expect(translate("en", "workbench.missingData", { count: 1 })).toBe(
      "1 dataset missing",
    );
  });

  it("中文不受影响：没有复数形的文案原样插值", () => {
    expect(translate("zh", "workbench.graphSize", { steps: 1, edges: 0 })).toBe(
      "1 个步骤 · 0 条连线",
    );
    expect(translate("zh", "template.stepCount", { count: 1 })).toBe(
      "共 1 个步骤",
    );
  });

  it("非数字的计数走复数形，不会崩", () => {
    // delete-body 传的是一个标签字符串（如 "≥3"），不是数字。
    expect(translate("en", "approval.cascadeCount", { count: "≥3" })).toBe(
      "Also deletes ≥3 downstream nodes",
    );
  });
});
