// 共享菜单：键盘可操作（上下 / Home / End / 回车 / Esc / Tab）、Esc 把焦点还给触发按钮、勾选类角色带 aria-checked。
import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { Menu, MenuItem, MenuLabel } from "./menu";

afterEach(cleanup);

function Fixture({ onPick = vi.fn() }: { onPick?: (v: string) => void }) {
  const [on, setOn] = useState(false);
  return (
    <Menu
      label="选项菜单"
      trigger={(props) => (
        <button {...props} aria-label="打开菜单">
          +
        </button>
      )}
    >
      <MenuLabel>分组</MenuLabel>
      <MenuItem label="甲" onSelect={() => onPick("a")} />
      <MenuItem label="乙" disabled onSelect={() => onPick("b")} />
      <MenuItem
        label="丙"
        role="menuitemcheckbox"
        checked={on}
        onSelect={() => setOn((v) => !v)}
      />
    </Menu>
  );
}

describe("Menu", () => {
  it("点触发按钮打开，菜单有名称，触发按钮 aria-expanded 同步", async () => {
    render(<Fixture />);
    const trigger = screen.getByRole("button", { name: "打开菜单" });
    expect(trigger).toHaveAttribute("aria-expanded", "false");
    await userEvent.click(trigger);
    expect(screen.getByRole("menu", { name: "选项菜单" })).toBeInTheDocument();
    expect(trigger).toHaveAttribute("aria-expanded", "true");
  });

  it("打开后焦点落在第一项；上下键循环移动并跳过禁用项；Home / End 到两端", async () => {
    render(<Fixture />);
    await userEvent.click(screen.getByRole("button", { name: "打开菜单" }));
    expect(screen.getByRole("menuitem", { name: "甲" })).toHaveFocus();
    await userEvent.keyboard("{ArrowDown}");
    expect(screen.getByRole("menuitemcheckbox", { name: "丙" })).toHaveFocus(); // 乙禁用，被跳过
    await userEvent.keyboard("{ArrowDown}");
    expect(screen.getByRole("menuitem", { name: "甲" })).toHaveFocus(); // 循环
    await userEvent.keyboard("{End}");
    expect(screen.getByRole("menuitemcheckbox", { name: "丙" })).toHaveFocus();
    await userEvent.keyboard("{Home}");
    expect(screen.getByRole("menuitem", { name: "甲" })).toHaveFocus();
  });

  it("键盘从触发按钮按下方向键即可打开；向上键从最后一项开始", async () => {
    render(<Fixture />);
    screen.getByRole("button", { name: "打开菜单" }).focus();
    await userEvent.keyboard("{ArrowUp}");
    expect(screen.getByRole("menuitemcheckbox", { name: "丙" })).toHaveFocus();
  });

  it("回车选择并关闭菜单；禁用项不触发", async () => {
    const onPick = vi.fn();
    render(<Fixture onPick={onPick} />);
    await userEvent.click(screen.getByRole("button", { name: "打开菜单" }));
    await userEvent.keyboard("{Enter}");
    expect(onPick).toHaveBeenCalledWith("a");
    expect(screen.queryByRole("menu")).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "打开菜单" }));
    await userEvent.click(screen.getByRole("menuitem", { name: "乙" }));
    expect(onPick).toHaveBeenCalledTimes(1);
  });

  it("勾选类菜单项带 aria-checked，选中后状态翻转", async () => {
    render(<Fixture />);
    await userEvent.click(screen.getByRole("button", { name: "打开菜单" }));
    const item = screen.getByRole("menuitemcheckbox", { name: "丙" });
    expect(item).toHaveAttribute("aria-checked", "false");
    await userEvent.click(item);
    await userEvent.click(screen.getByRole("button", { name: "打开菜单" }));
    expect(screen.getByRole("menuitemcheckbox", { name: "丙" })).toHaveAttribute(
      "aria-checked",
      "true",
    );
  });

  it("Esc 关闭并把焦点还给触发按钮；点击外部也关闭", async () => {
    render(
      <div>
        <Fixture />
        <p>外面</p>
      </div>,
    );
    const trigger = screen.getByRole("button", { name: "打开菜单" });
    await userEvent.click(trigger);
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByRole("menu")).toBeNull();
    expect(trigger).toHaveFocus();
    await userEvent.click(trigger);
    await userEvent.click(screen.getByText("外面"));
    expect(screen.queryByRole("menu")).toBeNull();
  });

  it("Tab 离开时关闭菜单", async () => {
    render(<Fixture />);
    await userEvent.click(screen.getByRole("button", { name: "打开菜单" }));
    await userEvent.keyboard("{Tab}");
    expect(screen.queryByRole("menu")).toBeNull();
  });
});

describe("Menu 子菜单", () => {
  function SubFixture({ onPick }: { onPick: (v: string) => void }) {
    return (
      <Menu
        label="主菜单"
        trigger={(props) => (
          <button {...props} aria-label="打开菜单">
            +
          </button>
        )}
        subviews={{
          mode: {
            title: "模式",
            children: (
              <>
                <MenuItem label="慢" role="menuitemradio" checked onSelect={() => onPick("slow")} />
                <MenuItem label="快" role="menuitemradio" onSelect={() => onPick("fast")} />
              </>
            ),
          },
        }}
      >
        <MenuItem label="甲" onSelect={() => onPick("a")} />
        <MenuItem label="模式" submenu="mode" value="慢" />
      </Menu>
    );
  }

  it("子菜单行带当前值与 aria-haspopup；点开后只剩子视图与「返回」，选完关闭整个菜单", async () => {
    const onPick = vi.fn();
    render(<SubFixture onPick={onPick} />);
    await userEvent.click(screen.getByRole("button", { name: "打开菜单" }));
    const row = screen.getByRole("menuitem", { name: /模式/ });
    expect(row).toHaveAttribute("aria-haspopup", "menu");
    expect(row).toHaveTextContent("慢");
    await userEvent.click(row);
    expect(screen.queryByRole("menuitem", { name: "甲" })).toBeNull();
    expect(screen.getByTestId("menu-back")).toBeInTheDocument();
    expect(screen.getByRole("menuitemradio", { name: "慢" })).toHaveAttribute("aria-checked", "true");
    await userEvent.click(screen.getByRole("menuitemradio", { name: "快" }));
    expect(onPick).toHaveBeenCalledWith("fast");
    expect(screen.queryByRole("menu")).toBeNull();
  });

  it("进入子视图后焦点在其第一项；ArrowLeft 回到根视图；关闭再打开回到根视图", async () => {
    render(<SubFixture onPick={vi.fn()} />);
    await userEvent.click(screen.getByRole("button", { name: "打开菜单" }));
    await userEvent.click(screen.getByRole("menuitem", { name: /模式/ }));
    expect(screen.getByTestId("menu-back")).toHaveFocus();
    await userEvent.keyboard("{ArrowLeft}");
    expect(screen.getByRole("menuitem", { name: "甲" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("menuitem", { name: /模式/ }));
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByRole("menu")).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "打开菜单" }));
    expect(screen.getByRole("menuitem", { name: "甲" })).toBeInTheDocument();
  });

  it("开关类菜单项（menuitemcheckbox）画成开关；keepOpen 时点选后菜单保持打开", async () => {
    function Toggle() {
      const [on, setOn] = useState(false);
      return (
        <Menu label="m" trigger={(props) => <button {...props}>o</button>}>
          <MenuItem label="开关" role="menuitemcheckbox" checked={on} keepOpen onSelect={() => setOn((v) => !v)} />
        </Menu>
      );
    }
    render(<Toggle />);
    await userEvent.click(screen.getByRole("button", { name: "o" }));
    const item = screen.getByRole("menuitemcheckbox", { name: "开关" });
    expect(item.querySelector("span.rounded-full")).not.toBeNull();
    await userEvent.click(item);
    expect(screen.getByRole("menuitemcheckbox", { name: "开关" })).toHaveAttribute("aria-checked", "true");
  });
});
