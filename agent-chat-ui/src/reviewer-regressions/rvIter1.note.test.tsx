import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { DemoPresets } from "@/components/thread/chat/DemoPresets";

it("示例运行卡的注意事项以可见文字展示", async () => {
  const preset = {
    id: "p",
    kind: "example",
    thread_id: "example-1",
    title: { zh: "示例", en: "Example" },
    description: { zh: "示例说明", en: "Description" },
    note: {
      zh: "长任务，可能只完成部分步骤",
      en: "Long task; partial completion is possible",
    },
  };
  vi.stubGlobal(
    "fetch",
    vi
      .fn()
      .mockResolvedValue(
        new Response(JSON.stringify({ presets: [preset] }), { status: 200 }),
      ),
  );
  const opened = vi.fn();
  const user = userEvent.setup();
  render(<DemoPresets onStarted={opened} />);
  expect(await screen.findByText("长任务，可能只完成部分步骤")).toBeVisible();
  const card = screen.getByRole("button", { name: "查看完整过程: 示例" });
  await user.tab();
  expect(card).toHaveFocus();
  expect(card.className).toContain("focus-visible:ring-2");
  await user.keyboard("{Enter}");
  expect(opened).toHaveBeenCalledWith("example-1");
});
