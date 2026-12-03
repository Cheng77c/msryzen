// 产物标签页（方案 A「标题下拉切换」）：没有常驻清单栏，未打开时整面板是卡片
// 列表；打开后面板头部一行，单个产物无切换箭头，多个产物用标题下拉切换。
import type { Message } from "@langchain/langgraph-sdk";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ArtifactProvider } from "../../artifact";
import {
  ArtifactCard,
  type ArtifactDescriptor,
} from "../../messages/artifacts/ArtifactCard";
import type { DockTabProps } from "../dock-types";
import { ArtifactsTab } from "./ArtifactsTab";

const stream = vi.hoisted(() => ({ messages: [] as unknown[] }));
vi.mock("@/providers/Stream", () => ({ useStreamContext: () => stream }));

const report: ArtifactDescriptor = {
  artifact_id: "report",
  version: 2,
  title: "Search report",
  kind: "markdown",
  mime: "text/markdown",
  bytes: 19456,
  sha256: "a",
  url: "/artifacts/report?version=2&thread_id=t1",
};
const volcano: ArtifactDescriptor = {
  artifact_id: "volcano",
  version: 1,
  title: "Volcano plot",
  kind: "markdown",
  mime: "text/markdown",
  bytes: 81920,
  sha256: "b",
  url: "/artifacts/volcano?version=1&thread_id=t1",
};

const props: DockTabProps = {
  threadId: "t1",
  workspace: null,
  active: true,
  params: {},
  setParams: () => {},
  requestFocus: () => {},
  insertIntoComposer: () => {},
  closeDock: () => {},
};

function toolMessages(artifacts: ArtifactDescriptor[]): Message[] {
  return artifacts.map(
    (data, i) =>
      ({
        type: "tool",
        id: `m${i}`,
        name: "create_artifact",
        tool_call_id: `c${i}`,
        content: JSON.stringify({ ok: true, kind: "artifact", data }),
      }) as Message,
  );
}

function renderTab(artifacts: ArtifactDescriptor[], chat?: React.ReactNode) {
  stream.messages = toolMessages(artifacts);
  return render(
    <ArtifactProvider>
      <ArtifactsTab {...props} />
      {chat}
    </ArtifactProvider>,
  );
}

beforeEach(() => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string) => {
      const id = input.includes("/artifacts/volcano") ? volcano : report;
      if (input.includes("/versions?")) {
        return { ok: true, json: async () => ({ versions: [id] }) };
      }
      return {
        ok: true,
        text: async () => (id === volcano ? "Volcano body" : "Report body"),
      };
    }),
  );
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("ArtifactsTab", () => {
  it("没有产物时显示空状态文案", () => {
    renderTab([]);
    expect(screen.getByText("还没有产物")).toBeInTheDocument();
    expect(screen.queryByTestId("artifact-panel")).not.toBeInTheDocument();
  });

  it("未打开任何产物时整个面板是卡片列表，没有常驻清单栏", () => {
    renderTab([report, volcano]);
    const list = screen.getByTestId("artifact-list");
    expect(list).not.toHaveAttribute("hidden");
    expect(
      within(list).getByRole("button", { name: "打开 Search report" }),
    ).toBeInTheDocument();
    expect(
      within(list).getByRole("button", { name: "打开 Volcano plot" }),
    ).toBeInTheDocument();
    expect(screen.queryByTestId("artifact-panel")).not.toBeInTheDocument();
  });

  it("单个产物：打开后没有切换箭头，全屏按钮仍在且 Esc 退出", async () => {
    // 同一产物的两个版本只出一张卡（按 artifact_id 去重，保留最新版本）。
    renderTab([{ ...report, version: 1 }, report]);
    const openButtons = screen.getAllByRole("button", {
      name: "打开 Search report",
    });
    expect(openButtons).toHaveLength(1);

    fireEvent.click(openButtons[0]);
    const panel = await screen.findByTestId("artifact-panel");
    expect(await within(panel).findByText("Report body")).toBeInTheDocument();
    expect(within(panel).getByText("Search report")).toBeInTheDocument();
    expect(screen.getByTestId("artifact-list")).toHaveAttribute("hidden");
    expect(screen.queryByTestId("artifact-switcher")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("artifact-fullscreen"));
    expect(panel).toHaveAttribute("data-fullscreen", "on");
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() =>
      expect(panel).toHaveAttribute("data-fullscreen", "off"),
    );
  });

  it("打开后可以回到产物列表，再点卡片仍能打开", async () => {
    renderTab([report, volcano]);
    fireEvent.click(screen.getByRole("button", { name: "打开 Search report" }));
    expect(await screen.findByText("Report body")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "返回产物列表" }));
    expect(screen.getByTestId("artifact-list")).not.toHaveAttribute("hidden");
    fireEvent.click(screen.getByRole("button", { name: "打开 Volcano plot" }));
    expect(await screen.findByText("Volcano body")).toBeInTheDocument();
    expect(screen.getByTestId("artifact-list")).toHaveAttribute("hidden");
  });

  it("多个产物：标题下拉列出全部产物，键盘可达，选中后在同一个槽里打开", async () => {
    renderTab([report, volcano]);
    fireEvent.click(screen.getByRole("button", { name: "打开 Search report" }));
    expect(await screen.findByText("Report body")).toBeInTheDocument();

    const trigger = screen.getByRole("button", {
      name: "切换产物（当前：Search report）",
    });
    expect(trigger).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(trigger);

    const menu = screen.getByRole("menu", { name: "产物列表" });
    const items = within(menu).getAllByRole("menuitemradio");
    expect(items.map((el) => el.textContent)).toEqual([
      "Search report文档 · MD · 19.0 KB",
      "Volcano plot文档 · MD · 80.0 KB",
    ]);
    expect(items[0]).toHaveAttribute("aria-checked", "true");
    await waitFor(() => expect(items[0]).toHaveFocus());

    // 方向键移动，Esc 关闭并把焦点还给标题；全屏没有被顺带触发。
    fireEvent.keyDown(items[0], { key: "ArrowDown" });
    expect(items[1]).toHaveFocus();
    fireEvent.keyDown(items[1], { key: "Escape" });
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
    expect(trigger).toHaveFocus();

    // 标题上按向下键重新打开，选第二个产物。
    fireEvent.keyDown(trigger, { key: "ArrowDown" });
    fireEvent.click(
      within(screen.getByRole("menu")).getAllByRole("menuitemradio")[1],
    );
    expect(await screen.findByText("Volcano body")).toBeInTheDocument();
    expect(screen.queryByText("Report body")).not.toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "切换产物（当前：Volcano plot）" }),
    ).toBeInTheDocument();
    expect(screen.getAllByTestId("artifact-panel")).toHaveLength(1);
  });

  it("聊天流里的卡片点开后落在同一个槽里，也带切换菜单", async () => {
    renderTab(
      [report, volcano],
      <ArtifactCard artifact={volcano} />,
    );
    const [, chatCard] = screen.getAllByRole("button", {
      name: "打开 Volcano plot",
    });
    fireEvent.click(chatCard);
    expect(await screen.findByText("Volcano body")).toBeInTheDocument();
    expect(screen.getByTestId("artifact-switcher")).toBeInTheDocument();

    // 再从标签页里打开另一个：门户槽互斥，始终只有一个面板。
    fireEvent.click(screen.getByTestId("artifact-switcher"));
    fireEvent.click(
      within(screen.getByRole("menu")).getAllByRole("menuitemradio")[0],
    );
    expect(await screen.findByText("Report body")).toBeInTheDocument();
    expect(screen.getAllByTestId("artifact-panel")).toHaveLength(1);
  });
});
