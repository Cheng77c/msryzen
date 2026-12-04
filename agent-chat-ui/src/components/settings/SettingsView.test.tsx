// 设置全屏视图（轨道 settings-shell，Task 1）。
//
// 这个文件盯的是**壳子**：两栏结构、分区切换，以及四项可访问性——目录选择器的
// portal 与焦点、Esc 关闭、关闭后焦点回到触发按钮、从窄屏历史抽屉进设置的那条
// 路径。选择器那条的完整走查在 `SettingsSheet.test.tsx` 里（它本来就测到了报告
// 那一步），这里只钉住「壳子换成全屏之后，它 portal 的落点仍是视图内部」。
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, describe, expect, it, vi } from "vitest";

import { Sheet, SheetContent, SheetTitle } from "@/components/ui/sheet";
import { resetToolRegistry, type RegistryTool } from "@/lib/tool-registry/registry";
import { SettingsButton } from "./SettingsSheet";
import { SettingsView } from "./SettingsView";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

const SAGE: RegistryTool = {
  name: "sage", label: "Sage", summary: "", family: ["bottom-up", "search-engine"],
  version: "0.14", origin: "builtin", enabled: true, available: true,
  unavailable_reason: null, multi_parent: "single", inputs: [], outputs: [],
};

function stubRegistry() {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const body = /\/api\/tools(\?|$)/.test(url)
      ? { rev: "r1", tools: [SAGE], invalid: [] }
      : {};
    return { ok: true, status: 200, json: async () => body } as Response;
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

const gear = () => screen.getByRole("button", { name: "设置" });

afterEach(() => {
  cleanup();
  resetToolRegistry();
  vi.unstubAllGlobals();
});

describe("设置全屏视图", () => {
  it("是覆盖整屏的一层，左边分区导航、右边内容区，默认停在工具管理", async () => {
    stubRegistry();
    const user = userEvent.setup();
    render(
      <NuqsTestingAdapter searchParams="?threadId=t1">
        <SettingsButton />
      </NuqsTestingAdapter>,
    );

    await user.click(gear());
    const view = await screen.findByRole("dialog", { name: "设置" });

    // 仍旧是那层模态基座（选择器的 portal、焦点与 Esc 全指望它），
    // 只是从居中的一个盒子撑成了整屏。
    expect(view).toHaveAttribute("data-slot", "dialog-content");
    expect(view).toHaveClass("inset-0", "m-auto");
    expect(view).toHaveClass("max-w-none", "rounded-2xl");
    expect(document.querySelector('[data-slot="dialog-overlay"]')).not.toBeNull();

    // 左边是导航，不是又一个 section——`section h2` 是「当前这页是什么」的锚点。
    const nav = within(view).getByRole("navigation", { name: "设置分区" });
    expect(within(nav).getAllByRole("button").map((b) => b.textContent)).toEqual([
      "模型",
      "工具管理",
      "已装工具",
      "技能",
      "记忆",
      "预设与模板",
      "连接",
      "权限",
      "外观",
    ]);
    expect(within(nav).getByRole("button", { name: "工具管理" })).toHaveAttribute(
      "aria-current",
      "page",
    );

    // 右边默认就是工具管理，表格照常拉起来。
    const region = within(view).getByRole("region", { name: "工具管理" });
    expect(await within(region).findByTestId("tool-row-sage")).toBeInTheDocument();
  });

  it("切到「外观」：语言与界面缩放收在这一节里", async () => {
    stubRegistry();
    const user = userEvent.setup();
    render(
      <NuqsTestingAdapter searchParams="?threadId=t1">
        <SettingsButton />
      </NuqsTestingAdapter>,
    );

    await user.click(gear());
    const view = await screen.findByRole("dialog", { name: "设置" });
    await within(view).findByTestId("tool-row-sage");
    // 一期之前这两个下拉是跟工具管理平铺在同一屏上的。
    expect(within(view).queryByTestId("lang-select")).toBeNull();

    await user.click(within(view).getByRole("button", { name: "外观" }));

    const region = within(view).getByRole("region", { name: "外观" });
    expect(within(region).getByTestId("ui-scale-select")).toBeInTheDocument();
    expect(within(region).getByTestId("lang-select")).toBeInTheDocument();
    // 一次只显示一节。
    expect(within(view).queryByRole("region", { name: "工具管理" })).toBeNull();
    expect(within(view).getByRole("button", { name: "外观" })).toHaveAttribute(
      "aria-current",
      "page",
    );
  });

  it("Esc 关闭，焦点回到触发它的齿轮按钮", async () => {
    stubRegistry();
    const user = userEvent.setup();
    render(
      <NuqsTestingAdapter searchParams="?threadId=t1">
        <SettingsButton />
      </NuqsTestingAdapter>,
    );

    await user.click(gear());
    const view = await screen.findByRole("dialog", { name: "设置" });
    // 打开期间焦点锁在视图里，而不是留在底下那棵树上。
    await waitFor(() =>
      expect(view.contains(document.activeElement)).toBe(true),
    );

    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    // 焦点归还要等一拍：Radix 把它放在卸载之后的一个 `setTimeout(…, 0)` 里
    // （为了绕开一个 React 的旧 bug），紧接着断言会抓到还没还回来的那一帧。
    await waitFor(() => expect(gear()).toHaveFocus());
  });

  it("全屏打开时底下的聊天不卸载，也不改应用路由", async () => {
    stubRegistry();
    const user = userEvent.setup();
    const url = window.location.href;
    render(
      <NuqsTestingAdapter searchParams="?threadId=t1">
        <div data-testid="chat-underneath">running</div>
        <SettingsButton />
      </NuqsTestingAdapter>,
    );

    await user.click(gear());
    await screen.findByRole("dialog", { name: "设置" });

    // 底下那棵树原地留着：正在跑的运行与聊天状态不会因为开了设置而重挂。
    expect(screen.getByTestId("chat-underneath")).toBeInTheDocument();
    expect(window.location.href).toBe(url);
  });

  // 窄视口下侧栏是一个抽屉，设置按钮跟着进了抽屉（history/index.tsx 的注释写
  // 明了原因：那一档视口下它是唯一的入口）。抽屉自己也是一层模态，所以这条路径
  // 是「模态里再开一层模态」——两层都用 Radix 的同一套实现，栈顶必须是设置。
  it("从窄屏历史抽屉进设置：视图可操作，Esc 只关设置、抽屉留着", async () => {
    stubRegistry();
    const user = userEvent.setup();
    render(
      <NuqsTestingAdapter searchParams="?threadId=t1">
        <Sheet open>
          <SheetContent side="left">
            <SheetTitle>历史</SheetTitle>
            <SettingsButton />
          </SheetContent>
        </Sheet>
      </NuqsTestingAdapter>,
    );

    const drawer = screen.getByRole("dialog", { name: "历史" });
    await user.click(within(drawer).getByRole("button", { name: "设置" }));

    const view = await screen.findByRole("dialog", { name: "设置" });
    await within(view).findByTestId("tool-row-sage");
    // 真的能点：抽屉那层模态没有把设置视图锁在 `pointer-events: none` 底下。
    // user-event 在这一点上与真实浏览器一致，点不动就会直接失败。
    await user.click(within(view).getByRole("button", { name: "外观" }));
    expect(within(view).getByRole("region", { name: "外观" })).toBeInTheDocument();

    await user.keyboard("{Escape}");
    await waitFor(() =>
      expect(screen.queryByRole("dialog", { name: "设置" })).toBeNull(),
    );
    expect(screen.getByRole("dialog", { name: "历史" })).toBeInTheDocument();
    await waitFor(() =>
      expect(within(drawer).getByRole("button", { name: "设置" })).toHaveFocus(),
    );
  });

  it("hides installed-programs nav tab in Linux sandbox mode and falls back to tools", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/tools/supply/state")) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            complete: true,
            detected: true,
            detect_only: [],
            platform: "linux",
            sandbox_profile: "sandbox",
          }),
        } as Response;
      }
      if (url.endsWith("/api/tool-trust/programs")) {
        return {
          ok: true,
          status: 200,
          json: async () => ({ candidates: [], records: [], platform: "linux", sandbox_profile: "sandbox" }),
        } as Response;
      }
      if (/\/api\/tools(\?|$)/.test(url)) {
        return { ok: true, status: 200, json: async () => ({ rev: "r1", tools: [SAGE], invalid: [] }) } as Response;
      }
      return { ok: true, status: 200, json: async () => ({}) } as Response;
    });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <NuqsTestingAdapter searchParams="?threadId=t1">
        <SettingsView open onOpenChange={() => {}} initialSection="installed" />
      </NuqsTestingAdapter>,
    );

    const view = await screen.findByRole("dialog", { name: "设置" });
    await waitFor(() => expect(within(view).queryByTestId("settings-nav-installed")).toBeNull());
    expect(within(view).getByTestId("settings-nav-tools")).toHaveAttribute("aria-current", "page");
    expect(await within(view).findByTestId("tool-row-sage")).toBeInTheDocument();
  });
});
