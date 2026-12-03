// 模板库: a template whose tools cannot run here is greyed out with each
// reason written on it; one whose tools merely could not be confirmed is only
// annotated (backend: GET /api/templates `runnable` / `unavailable_tools`).
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { TemplateGallery } from "./TemplateGallery";

const toastCalls = vi.hoisted(() => ({ warning: vi.fn(), error: vi.fn(), success: vi.fn() }));
vi.mock("sonner", () => ({ toast: toastCalls }));

const TEMPLATES = [
  { id: "fits", label: "能运行", origin: "official", step_count: 2, runnable: true, unavailable_tools: [] },
  {
    id: "blocked", label: "缺工具", origin: "official", step_count: 3, runnable: false,
    unavailable_tools: [
      { tool: "easypqp", state: "missing", reason: "找不到程序 easypqp" },
      { tool: "diaumpire", state: "disabled", reason: "工具「DIA-Umpire」已在设置中停用" },
    ],
  },
  {
    id: "maybe", label: "未确认", origin: "official", step_count: 2, runnable: true,
    unavailable_tools: [{ tool: "sage", state: "unverified", reason: "无法确认 sage 是否存在" }],
  },
  { id: "old", label: "旧后端", origin: "official", step_count: 1 },
];

beforeEach(() => {
  vi.unstubAllGlobals();
  vi.stubGlobal("fetch", vi.fn(async () => ({
    ok: true, json: async () => ({ templates: TEMPLATES }),
  }) as Response));
});
afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

async function open() {
  const onLoad = vi.fn();
  render(<TemplateGallery onLoad={onLoad} />);
  await screen.findByTestId("wb-tpl-fits");
  return onLoad;
}

describe("TemplateGallery availability", () => {
  it("greys out a template that cannot run and writes every reason on it", async () => {
    await open();
    const card = screen.getByTestId("wb-tpl-blocked");
    expect(card).toHaveAttribute("aria-disabled", "true");
    expect(card).toHaveAttribute("draggable", "false");
    expect(card.className).toContain("wb-tpl-card--unavailable");
    expect(card).toHaveTextContent("本机不可运行");
    expect(card).toHaveTextContent("找不到程序 easypqp");
    expect(card).toHaveTextContent("工具「DIA-Umpire」已在设置中停用");
  });

  it("does not load a template that cannot run, and says why instead", async () => {
    const onLoad = await open();
    fireEvent.click(screen.getByTestId("wb-tpl-blocked"));
    expect(onLoad).not.toHaveBeenCalled();
    await waitFor(() =>
      expect(toastCalls.warning).toHaveBeenCalledWith(expect.stringContaining("找不到程序 easypqp")),
    );
  });

  it("only annotates a template whose tool is unverified: not greyed, still loads", async () => {
    const onLoad = await open();
    const card = screen.getByTestId("wb-tpl-maybe");
    expect(card).not.toHaveAttribute("aria-disabled", "true");
    expect(card.className).not.toContain("wb-tpl-card--unavailable");
    expect(card).toHaveTextContent("无法确认 sage 是否存在");
    fireEvent.click(card);
    expect(onLoad).toHaveBeenCalledWith("maybe");
  });

  it("leaves a runnable template and a list from an older backend untouched", async () => {
    const onLoad = await open();
    for (const id of ["fits", "old"]) {
      const card = screen.getByTestId(`wb-tpl-${id}`);
      expect(card).not.toHaveAttribute("aria-disabled", "true");
      expect(card).toHaveAttribute("draggable", "true");
    }
    fireEvent.click(screen.getByTestId("wb-tpl-fits"));
    expect(onLoad).toHaveBeenCalledWith("fits");
  });
});
