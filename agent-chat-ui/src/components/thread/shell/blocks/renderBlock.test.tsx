/**
 * 渲染链的三条硬规则（设计稿 §5.2）：查不到 / 验不过一律降级卡，不抛异常；
 * `message` 是纯文本兜底；降级卡里能翻出原始 JSON。
 */
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { resetToolRegistry } from "@/lib/tool-registry/registry";
import { resetToolSetupStore } from "@/lib/tool-registry/setup-store";
import { RenderBlock, isUiBlockData } from "./renderBlock";

afterEach(() => {
  cleanup();
  resetToolSetupStore();
  resetToolRegistry();
});

const METRIC = {
  block_version: 1,
  component: "metric_grid",
  props: { metrics: [{ label: "target PSM", value: 12483 }] },
};

describe("isUiBlockData", () => {
  it("认得 component 是字符串的那种载荷", () => {
    expect(isUiBlockData(METRIC)).toBe(true);
    expect(isUiBlockData({ component: 1 })).toBe(false);
    expect(isUiBlockData(null)).toBe(false);
    expect(isUiBlockData("metric_grid")).toBe(false);
  });
});

describe("RenderBlock", () => {
  it("正常路径：查表、校验、渲染出那个组件", () => {
    render(<RenderBlock data={METRIC} />);
    expect(screen.getByTestId("ui-block")).toHaveAttribute(
      "data-component",
      "metric_grid",
    );
    expect(screen.getByTestId("block-metric-grid")).toBeInTheDocument();
    expect(screen.getByText("target PSM")).toBeInTheDocument();
    // 数字按本地习惯分节，不是原样 12483。
    expect(screen.getByText("12,483")).toBeInTheDocument();
    expect(screen.queryByTestId("block-fallback")).toBeNull();
  });

  it("组件 id 不认识 → 降级卡，不是白屏也不是异常", () => {
    expect(() =>
      render(
        <RenderBlock
          data={{ component: "volcano_plot_3d", props: {} }}
          message="q<=0.01 的 target PSM 共 12,483 条"
        />,
      ),
    ).not.toThrow();
    expect(screen.getByTestId("block-fallback")).toBeInTheDocument();
    // 第二条规则：组件塌了，纯文本兜底还在。
    expect(
      screen.getByText("q<=0.01 的 target PSM 共 12,483 条"),
    ).toBeInTheDocument();
  });

  it("props 写坏 → 降级卡，且说得出坏在哪一项", () => {
    render(
      <RenderBlock data={{ component: "callout", props: { title: 42 } }} />,
    );
    const card = screen.getByTestId("block-fallback");
    expect(card).toBeInTheDocument();
    expect(card.textContent).toContain("intent");
  });

  it("版本比前端新 → 降级卡（新语义不许按老规矩解读）", () => {
    render(<RenderBlock data={{ ...METRIC, block_version: 2 }} />);
    expect(screen.getByTestId("block-fallback")).toBeInTheDocument();
  });

  it("版本比前端旧 → 照常渲染", () => {
    render(<RenderBlock data={{ ...METRIC, block_version: 0 }} />);
    expect(screen.getByTestId("block-metric-grid")).toBeInTheDocument();
  });

  it("data 根本不是 ui_block 的形状 → 降级卡", () => {
    render(<RenderBlock data={{ artifact_id: "x" }} />);
    expect(screen.getByTestId("block-fallback")).toBeInTheDocument();
  });

  it("降级卡能展开原始 JSON —— 数据不能因为组件不认识就消失", () => {
    render(<RenderBlock data={{ component: "nope", props: { n: 7 } }} />);
    const toggle = screen.getByRole("button");
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText(/"n": 7/)).toBeInTheDocument();
  });
});

describe("目录里的组件各自能渲染", () => {
  it("callout 同时给图标与文字，不只靠颜色", () => {
    render(
      <RenderBlock
        data={{
          component: "callout",
          props: { intent: "warn", title: "FDR 偏高", body: "建议收紧" },
        }}
      />,
    );
    const card = screen.getByTestId("block-callout");
    expect(card).toHaveAttribute("data-intent", "warn");
    // 语义的文字标签
    expect(card.textContent).toContain("注意");
    expect(card.querySelector("svg")).not.toBeNull();
  });

  it("table 可排序，且超出上限时说明只显示了一部分", () => {
    render(
      <RenderBlock
        data={{
          component: "table",
          props: {
            columns: ["名称", "数量"],
            rows: [
              ["b", 2],
              ["a", 30],
              ["c", 1],
            ],
            max_rows: 2,
          },
        }}
      />,
    );
    expect(screen.getByText("仅显示前若干行")).toBeInTheDocument();
    const header = screen.getByRole("button", { name: /数量/ });
    fireEvent.click(header);
    expect(header.closest("th")).toHaveAttribute("aria-sort", "ascending");
    // 升序取前两行 = 1 与 2，30 被截掉。
    expect(screen.getByText("1")).toBeInTheDocument();
    expect(screen.queryByText("30")).toBeNull();
  });

  it("file_list 把字节数显示成人看得懂的量级", () => {
    render(
      <RenderBlock
        data={{
          component: "file_list",
          props: { files: [{ path: "/ws/out.tsv", bytes: 2048, type: "tsv" }] },
        }}
      />,
    );
    expect(screen.getByText("/ws/out.tsv")).toBeInTheDocument();
    expect(screen.getByText("2.0 KB")).toBeInTheDocument();
  });

  it("viewer_link 只放行 http(s)，别的协议不进 href", () => {
    render(
      <RenderBlock
        data={{
          component: "viewer_link",
          props: {
            name: "SW620",
            url: "javascript:alert(1)",
            views: [
              { id: "prsm", title: "PrSM", url: "https://viewer.test/a/prsm" },
            ],
          },
        }}
      />,
    );
    const links = screen.getAllByRole("link");
    expect(links).toHaveLength(1);
    expect(links[0]).toHaveAttribute("href", "https://viewer.test/a/prsm");
    expect(links[0]).toHaveAttribute("rel", "noreferrer");
  });

  it("viewer_link 连一个能打开的链接都没有时给一句说明，不是空卡", () => {
    render(
      <RenderBlock
        data={{ component: "viewer_link", props: { views: [] } }}
      />,
    );
    expect(screen.getByText("可视化链接不可用。")).toBeInTheDocument();
  });

  it("comparison 两边并排", () => {
    render(
      <RenderBlock
        data={{
          component: "comparison",
          props: {
            left: { title: "收紧前", items: [{ label: "PSM", value: 780 }] },
            right: { title: "收紧后", items: [{ label: "PSM", value: 631 }] },
          },
        }}
      />,
    );
    expect(screen.getByText("收紧前")).toBeInTheDocument();
    expect(screen.getByText("631")).toBeInTheDocument();
  });

  it("key_values 列名值对", () => {
    render(
      <RenderBlock
        data={{
          component: "key_values",
          props: { items: [{ label: "工作区", value: "/ws", hint: "线程" }] },
        }}
      />,
    );
    expect(screen.getByTestId("block-key-values").textContent).toContain("/ws");
  });

  it("tool_setup_card renders through RenderBlock without throwing outside StreamProvider", () => {
    render(
      <RenderBlock
        data={{
          block_version: 1,
          component: "tool_setup_card",
          props: {
            tools: ["msfragger"],
            modules: ["bottomup-open"],
            context: "Needed for peptide identification.",
          },
        }}
      />,
    );
    expect(screen.getByTestId("ui-block")).toHaveAttribute(
      "data-component",
      "tool_setup_card",
    );
    expect(screen.getByTestId("block-tool-setup-card")).toBeInTheDocument();
    expect(screen.queryByTestId("block-fallback")).toBeNull();
  });
});
