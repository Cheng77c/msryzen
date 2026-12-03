// 界面优先启动：分析引擎还没就绪时，需要读后端的设置分区显示等待说明（不发请求、不报错），
// 不需要后端的「外观」照常可用；就绪后自动显示真正的内容。
import { cleanup, render, screen } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, describe, expect, it, vi } from "vitest";

import { SettingsView } from "./SettingsView";

const engine = vi.hoisted(() => ({ state: "waiting" as "waiting" | "failed" | "ready" }));
vi.mock("@/lib/engine-ready", () => ({ useEngineReady: () => ({ engine: engine.state, viewerReady: true }) }));
vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));
vi.mock("./ModelsSection", () => ({ ModelsSection: () => <div data-testid="models-real" /> }));
vi.mock("./ToolManagement", () => ({ ToolManagement: () => <div data-testid="tools-real" /> }));

const fetchMock = vi.fn();
afterEach(() => {
  cleanup();
  fetchMock.mockReset();
});

const view = (section: string) =>
  render(
    <NuqsTestingAdapter>
      <SettingsView open onOpenChange={() => {}} initialSection={section as never} />
    </NuqsTestingAdapter>,
  );

describe("设置视图在分析引擎启动期间", () => {
  it("需要后端的分区：显示等待说明，不渲染真正的内容", () => {
    vi.stubGlobal("fetch", fetchMock);
    engine.state = "waiting";
    view("models");
    expect(screen.getByTestId("settings-engine-waiting").textContent).toBe("分析引擎正在准备，完成后将自动显示。");
    expect(screen.queryByTestId("models-real")).toBeNull();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("启动失败：给出说明", () => {
    engine.state = "failed";
    view("tools");
    expect(screen.getByTestId("settings-engine-waiting").textContent).toContain("未能启动");
  });

  it("「外观」不需要后端，等待期间照常显示", () => {
    engine.state = "waiting";
    view("appearance");
    expect(screen.queryByTestId("settings-engine-waiting")).toBeNull();
  });

  it("就绪：显示真正的内容", () => {
    engine.state = "ready";
    view("models");
    expect(screen.getByTestId("models-real")).toBeTruthy();
    expect(screen.queryByTestId("settings-engine-waiting")).toBeNull();
  });
});
