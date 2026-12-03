import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { LangProvider } from "@/i18n";
import { loadOwnedThreads } from "@/lib/owned-threads";
import { DemoPresets } from "./DemoPresets";

const preset = {
  id: "synthetic",
  title: { zh: "合成示例", en: "Synthetic example" },
  description: { zh: "一份小型数据", en: "A small synthetic dataset" },
  duration_minutes: 3,
};

function response(value: unknown, status = 200) {
  return new Response(JSON.stringify(value), { status, headers: { "content-type": "application/json" } });
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

it("shows no demo content when no presets are configured", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(response({ presets: [] })));
  const { container } = render(<DemoPresets onStarted={vi.fn()} />);
  await waitFor(() => expect(fetch).toHaveBeenCalled());
  await waitFor(() => expect(container.textContent).toBe(""));
});

it.each([
  ["zh", { zh: "en", en: "en" }, "题面语言：英文"],
  ["en", { zh: "zh", en: "zh" }, "Prompt language: Chinese"],
])("shows the actual prompt language when %s falls back", async (lang, prompt_languages, label) => {
  window.localStorage.setItem("td.lang", lang);
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(response({ presets: [{ ...preset, prompt_languages }] })));
  render(<LangProvider><DemoPresets onStarted={vi.fn()} /></LangProvider>);
  expect(await screen.findByText(label)).toBeInTheDocument();
});

it("shows a localized card, prepares a workspace and opens the new session", async () => {
  // 1f317fbf：整卡按钮的无障碍名称包含操作和标题。
  const opened = vi.fn();
  const fetchMock = vi.fn()
    .mockResolvedValueOnce(response({ presets: [preset] }))
    .mockResolvedValueOnce(response({ ticket_id: "ticket-1", status: "preparing" }, 202))
    .mockResolvedValueOnce(response({ status: "started", thread_id: "thread-1" }));
  vi.stubGlobal("fetch", fetchMock);
  window.localStorage.setItem("td.lang", "en");
  render(<LangProvider><DemoPresets onStarted={opened} /></LangProvider>);
  expect(await screen.findByText("Synthetic example")).toBeInTheDocument();
  expect(screen.getByText("A small synthetic dataset")).toBeInTheDocument();
  expect(screen.getByText(/3 min/)).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Start: Synthetic example" }));
  expect(await screen.findByText("Preparing workspace…")).toBeInTheDocument();
  await waitFor(() => expect(opened).toHaveBeenCalledWith("thread-1"));
  expect(fetchMock.mock.calls[1][0]).toBe("/api/demo-presets/synthetic/start");
});

it("shows the number ahead while queued and starts automatically", async () => {
  // 1f317fbf：整卡按钮的无障碍名称包含操作和标题。
  const opened = vi.fn();
  const fetchMock = vi.fn()
    .mockResolvedValueOnce(response({ presets: [preset] }))
    .mockResolvedValueOnce(response({ ticket_id: "ticket-2", status: "queued", ahead: 2 }, 202))
    .mockResolvedValueOnce(response({ status: "queued", ahead: 1 }))
    .mockResolvedValueOnce(response({ status: "started", thread_id: "thread-2" }));
  vi.stubGlobal("fetch", fetchMock);
  render(<DemoPresets onStarted={opened} />);
  expect(await screen.findByText("合成示例")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "开始: 合成示例" }));
  expect(await screen.findByText("排队中，前面还有 2 个")).toBeInTheDocument();
  expect(await screen.findByText("排队中，前面还有 1 个")).toBeInTheDocument();
  await waitFor(() => expect(opened).toHaveBeenCalledWith("thread-2"), { timeout: 5000 });
});

it("explains below the cards why a start is queued and that it starts on its own", async () => {
  window.localStorage.setItem("td.lang", "en");
  const fetchMock = vi.fn()
    .mockResolvedValueOnce(response({ presets: [preset] }))
    .mockResolvedValueOnce(response({ ticket_id: "ticket-3", status: "queued", ahead: 3, limit: 4 }, 202))
    .mockResolvedValue(response({ status: "queued", ahead: 3, limit: 4 }));
  vi.stubGlobal("fetch", fetchMock);
  render(<LangProvider><DemoPresets onStarted={vi.fn()} /></LangProvider>);
  fireEvent.click(await screen.findByRole("button", { name: "Start: Synthetic example" }));
  expect(await screen.findByText("Queued: 3 ahead")).toBeInTheDocument();
  expect(screen.getByTestId("demo-queue-detail")).toHaveTextContent(
    "Server busy: other reviewers' tasks are running (up to 4 at a time). 3 ahead of you. "
    + "Your run will start automatically — you can keep this page open or come back later; it will appear in the sidebar.",
  );
});

it("explains below the cards why a start is queued in zh", async () => {
  window.localStorage.setItem("td.lang", "zh");
  const fetchMock = vi.fn()
    .mockResolvedValueOnce(response({ presets: [preset] }))
    .mockResolvedValueOnce(response({ ticket_id: "ticket-4", status: "queued", ahead: 2, limit: 3 }, 202))
    .mockResolvedValue(response({ status: "queued", ahead: 2, limit: 3 }));
  vi.stubGlobal("fetch", fetchMock);
  render(<LangProvider><DemoPresets onStarted={vi.fn()} /></LangProvider>);
  fireEvent.click(await screen.findByRole("button", { name: "开始: 合成示例" }));
  expect(await screen.findByText("排队中，前面还有 2 个")).toBeInTheDocument();
  expect(screen.getByTestId("demo-queue-detail")).toHaveTextContent(
    "服务器繁忙：其他审稿人的任务正在运行（最多同时 3 个），前面还有 2 个。轮到时会自动开始，可保持页面打开，也可稍后回来，会话会出现在侧边栏。",
  );
});

it.each([
  // 1f317fbf：中文整卡按钮名称包含操作和标题。
  ["zh", "开始", "当前排队人数已满，请稍后再试"],
  // 1f317fbf：英文整卡按钮名称包含操作和标题。
  ["en", "Start", "The queue is full. Please try again later."],
])("shows a clear queue-full message in %s", async (lang, button, message) => {
  window.localStorage.setItem("td.lang", lang);
  vi.stubGlobal("fetch", vi.fn()
    .mockResolvedValueOnce(response({ presets: [preset] }))
    .mockResolvedValueOnce(response({ error: "Queue full" }, 429)));
  render(<LangProvider><DemoPresets onStarted={vi.fn()} /></LangProvider>);
  fireEvent.click(await screen.findByRole("button", { name: `${button}: ${preset.title[lang as "zh" | "en"]}` }));
  expect(await screen.findByText(message)).toBeInTheDocument();
  expect(screen.getByRole("button", { name: `${button}: ${preset.title[lang as "zh" | "en"]}` })).toBeEnabled();
});

it.each([
  ["zh", "已完成示例", "现场运行", "查看完整过程", "长任务，可能只完成部分步骤"],
  ["en", "Completed examples", "Run it yourself", "View complete process", "Long task; partial completion is possible"],
])("groups completed examples and live runs in %s", async (lang, examplesHeading, liveHeading, button, note) => {
  window.localStorage.setItem("td.lang", lang);
  const opened = vi.fn();
  const completed = {
    id: "finished", kind: "example", thread_id: "example-thread",
    title: { zh: "已完成", en: "Completed" },
    description: { zh: "完整过程", en: "Complete process" },
    model: { zh: "模型甲", en: "Model A" }, duration_minutes: 7,
  };
  const live = { ...preset, note: { zh: "长任务，可能只完成部分步骤", en: "Long task; partial completion is possible" } };
  const fetchMock = vi.fn().mockResolvedValue(response({ presets: [live, completed] }));
  vi.stubGlobal("fetch", fetchMock);
  render(<LangProvider><DemoPresets onStarted={opened} /></LangProvider>);
  expect(await screen.findByRole("heading", { name: examplesHeading })).toBeInTheDocument();
  expect(screen.getByRole("heading", { name: liveHeading })).toBeInTheDocument();
  expect(screen.getByText(note)).toBeInTheDocument();
  expect(screen.queryByText(lang === "zh" ? "模型甲" : "Model A")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: `${button}: ${completed.title[lang as "zh" | "en"]}` }));
  expect(opened).toHaveBeenCalledWith("example-thread");
  expect(fetchMock).toHaveBeenCalledTimes(1);
});

const study = (n: number, extra = {}) => ({
  id: `s${n}`,
  title: { zh: `心肌研究第${["一", "二", "三"][n - 1]}步：第${n}项分析（约 ${n} 分钟）`, en: `Cardiac study, step ${n}: analysis number ${n} (≈${n} min)` },
  description: { zh: "说明", en: "Description" },
  duration_minutes: n,
  ...extra,
});
const example = {
  id: "ex", kind: "example", thread_id: "t-1",
  title: { zh: "已完成示例", en: "Finished example" },
  description: { zh: "示例说明", en: "Example description" },
  duration_minutes: 20,
};

async function renderCards(presets: unknown[], lang = "en", onStarted = vi.fn()) {
  window.localStorage.setItem("td.lang", lang);
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(response({ presets })));
  render(<LangProvider><DemoPresets onStarted={onStarted} /></LangProvider>);
  await screen.findByRole("region", { name: lang === "en" ? "Demo cases" : "演示案例" });
  return onStarted;
}

it("separates completed examples from live runs under section headings", async () => {
  const opened = await renderCards([preset, example]);
  expect(screen.getByRole("heading", { name: "Completed examples" })).toBeInTheDocument();
  expect(screen.getByRole("heading", { name: "Run it yourself" })).toBeInTheDocument();
  const done = screen.getByRole("button", { name: "View complete process: Finished example" });
  const live = screen.getByRole("button", { name: "Start: Synthetic example" });
  expect(done).toHaveAttribute("data-kind", "example");
  expect(live).toHaveAttribute("data-kind", "live");
  expect(done).toHaveTextContent("View");
  expect(done).toHaveTextContent("20 min");
  expect(live).toHaveTextContent("Start");
  expect(live).toHaveTextContent("~3 min");
  fireEvent.click(done);
  expect(opened).toHaveBeenCalledWith("t-1");
});

it.each([
  ["en", "Cardiac study", "3 steps, to be run in order", "Step 2", "Analysis number 2"],
  ["zh", "心肌研究", "共 3 步，建议按顺序运行", "第 2 步", "第2项分析"],
])("groups step cards derived from titles in order (%s)", async (lang, name, count, stepLabel, shortTitle) => {
  await renderCards([study(3), study(1), study(2)], lang);
  const group = screen.getByRole("group", { name });
  expect(group).toHaveTextContent(count);
  const buttons = Array.from(group.querySelectorAll("button"));
  expect(buttons.map((b) => b.textContent)).toEqual([
    expect.stringContaining(lang === "en" ? "Step 1" : "第 1 步"),
    expect.stringContaining(stepLabel),
    expect.stringContaining(lang === "en" ? "Step 3" : "第 3 步"),
  ]);
  expect(buttons[1]).toHaveTextContent(shortTitle);
  // 组内标题已去掉研究名前缀与时长括注；无障碍名称保留完整标题。
  expect(buttons[1].textContent).not.toContain(name);
  expect(buttons[1].textContent).not.toContain("≈");
  expect(buttons[1].getAttribute("aria-label")).toContain(name);
});

it("uses explicit group and step fields and keeps the full title when it has no step pattern", async () => {
  const explicit = [1, 2].map((n) => ({
    id: `g${n}`, title: { zh: `分析 ${n}`, en: `Analysis ${n}` }, step: n,
    group: { zh: "某研究", en: "One study" }, description: { zh: "说明", en: "Description" }, duration_minutes: n,
  }));
  await renderCards(explicit.reverse());
  const group = screen.getByRole("group", { name: "One study" });
  expect(Array.from(group.querySelectorAll("button")).map((b) => b.getAttribute("aria-label"))).toEqual([
    "Start: Analysis 1", "Start: Analysis 2",
  ]);
});

it("falls back to plain cards when presets have no group information or a single step", async () => {
  await renderCards([preset, study(1)]);
  expect(screen.queryByRole("group")).toBeNull();
  expect(screen.getByRole("button", { name: /Start: Cardiac study, step 1: analysis number 1/ }))
    .toHaveTextContent("Cardiac study, step 1: analysis number 1");
});

it("keeps a long title on one line with the full title available as a tooltip and keyboard focus", async () => {
  const long = "A very long demo case title that cannot possibly fit on a single line of the card ".repeat(2).trim();
  await renderCards([{ ...preset, id: "long", title: { zh: "长标题", en: long } }]);
  const button = screen.getByRole("button", { name: `Start: ${long}` });
  expect(button.title.split("\n")[0]).toBe(long);
  expect(screen.getByText(long)).toHaveClass("truncate");
  button.focus();
  expect(button).toHaveFocus();
  expect(button).toHaveClass("focus-visible:ring-2");
});

it("hides timing-only notes and the model, but keeps caveats in a note", async () => {
  const timing = { zh: "典型耗时：10–15 分钟。", en: "Typical run time: 10–15 minutes." };
  const caveat = { zh: "典型耗时：60 分钟。可能只完成部分步骤。", en: "Typical run time: 60 minutes. Only some steps may finish." };
  await renderCards([
    { ...preset, id: "a", title: { zh: "甲", en: "Card A" }, note: timing, model: { zh: "m", en: "model-x" } },
    { ...preset, id: "b", title: { zh: "乙", en: "Card B" }, note: caveat },
  ]);
  const a = screen.getByRole("button", { name: "Start: Card A" });
  expect(a).not.toHaveTextContent("Typical run time");
  expect(a).not.toHaveTextContent("model-x");
  expect(a.title).toContain("Typical run time: 10–15 minutes.");
  const b = screen.getByRole("button", { name: "Start: Card B" });
  expect(b).toHaveTextContent("Only some steps may finish.");
  expect(b).not.toHaveTextContent("Typical run time");
});

it("capitalizes derived step titles and puts ungrouped cards before groups", async () => {
  await renderCards([study(1), study(2), preset]);
  const group = screen.getByRole("group", { name: "Cardiac study" });
  expect(group.querySelector("button")).toHaveTextContent("Analysis number 1");
  const plain = screen.getByRole("button", { name: "Start: Synthetic example" });
  expect(plain.compareDocumentPosition(group) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
});

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((r) => { resolve = r; });
  return { promise, resolve };
}

const second = { ...preset, id: "other", title: { zh: "另一示例", en: "Other example" } };

it("shows progress on the clicked card at once, disables the others and ignores a second click", async () => {
  const gate = deferred<Response>();
  const fetchMock = vi.fn()
    .mockResolvedValueOnce(response({ presets: [preset, second] }))
    .mockReturnValueOnce(gate.promise);
  vi.stubGlobal("fetch", fetchMock);
  window.localStorage.setItem("td.lang", "en");
  render(<LangProvider><DemoPresets onStarted={vi.fn()} /></LangProvider>);
  const clicked = await screen.findByRole("button", { name: "Start: Synthetic example" });
  fireEvent.click(clicked);
  // The start request has not returned: the feedback is already on the card itself.
  expect(clicked).toHaveAttribute("aria-busy", "true");
  expect(clicked).toHaveTextContent("Preparing workspace…");
  const other = screen.getByRole("button", { name: "Start: Other example" });
  expect(other).toBeDisabled();
  expect(other).not.toHaveTextContent("Preparing workspace…");
  fireEvent.click(clicked);
  fireEvent.click(other);
  expect(fetchMock).toHaveBeenCalledTimes(2);
  gate.resolve(response({ status: "failed" }, 202));
  await waitFor(() => expect(other).toBeEnabled());
});

it("restores the cards and shows a readable message when the start fails", async () => {
  const fetchMock = vi.fn()
    .mockResolvedValueOnce(response({ presets: [preset] }))
    .mockResolvedValueOnce(response({ error: "x" }, 500));
  vi.stubGlobal("fetch", fetchMock);
  window.localStorage.setItem("td.lang", "en");
  render(<LangProvider><DemoPresets onStarted={vi.fn()} /></LangProvider>);
  const card = await screen.findByRole("button", { name: "Start: Synthetic example" });
  fireEvent.click(card);
  expect(await screen.findByText("Unable to start the demo. Please try again later.")).toBeInTheDocument();
  await waitFor(() => expect(card).toBeEnabled());
  expect(card).not.toHaveAttribute("aria-busy");
});

it("renders compact list rows without card tags or section counts and places both sections side by side on wide screens", async () => {
  await renderCards([preset, example]);
  const region = screen.getByRole("region", { name: "Demo cases" });
  expect(region).toHaveClass("lg:max-w-[64rem]");
  expect(region.firstElementChild).toHaveClass("lg:grid-cols-2");
  expect(region.querySelector(".group\\/card")).toBeNull();

  const lists = region.querySelectorAll("ul.divide-y");
  expect(lists).toHaveLength(2);

  const done = screen.getByRole("button", { name: "View complete process: Finished example" });
  const live = screen.getByRole("button", { name: "Start: Synthetic example" });
  expect(done.closest("li")?.parentElement).toHaveClass("divide-y");
  expect(live.closest("li")?.parentElement).toHaveClass("divide-y");
  expect(done).not.toHaveTextContent("Completed");
  expect(live).not.toHaveTextContent("Live run");
  expect(screen.getByRole("heading", { name: "Completed examples" }).parentElement).not.toHaveTextContent("1");
  expect(screen.getByRole("heading", { name: "Run it yourself" }).parentElement).not.toHaveTextContent("1");
});

it("stacks single-section presets without two-column grid and indents grouped step rows", async () => {
  await renderCards([study(1), study(2), preset]);
  const region = screen.getByRole("region", { name: "Demo cases" });
  expect(region.firstElementChild).not.toHaveClass("lg:grid-cols-2");

  const plain = screen.getByRole("button", { name: "Start: Synthetic example" });
  expect(plain).not.toHaveClass("pl-6");

  const group = screen.getByRole("group", { name: "Cardiac study" });
  const groupedButtons = Array.from(group.querySelectorAll("ul.divide-y > li > button"));
  expect(groupedButtons).toHaveLength(2);
  for (const button of groupedButtons) {
    expect(button).toHaveClass("pl-6");
  }
});

it("renders Chinese row actions, durations, and section hints", async () => {
  await renderCards([preset, example], "zh");
  expect(screen.getByText("已完成的会话，可查看每一步、结果和报告；只读。")).toBeInTheDocument();
  expect(screen.getByText("在小数据集上新开一个会话运行；每项标注预计用时。")).toBeInTheDocument();
  const done = screen.getByRole("button", { name: "查看完整过程: 已完成示例" });
  const live = screen.getByRole("button", { name: "开始: 合成示例" });
  expect(done).toHaveTextContent("查看");
  expect(done).toHaveTextContent("20 分钟");
  expect(live).toHaveTextContent("开始");
  expect(live).toHaveTextContent("约 3 分钟");
});

it("records a started live preset thread id in owned threads", async () => {
  const opened = vi.fn();
  const fetchMock = vi.fn()
    .mockResolvedValueOnce(response({ presets: [preset] }))
    .mockResolvedValueOnce(response({ ticket_id: "ticket-own", status: "started", thread_id: "live-owned-1" }, 202));
  vi.stubGlobal("fetch", fetchMock);
  window.localStorage.setItem("td.lang", "en");
  render(<LangProvider><DemoPresets onStarted={opened} /></LangProvider>);
  fireEvent.click(await screen.findByRole("button", { name: "Start: Synthetic example" }));
  await waitFor(() => expect(opened).toHaveBeenCalledWith("live-owned-1"));
  expect(loadOwnedThreads()).toContain("live-owned-1");
});

it("does not add a read-only example thread id to owned threads when opened", async () => {
  const opened = await renderCards([preset, example], "en");
  const done = screen.getByRole("button", { name: "View complete process: Finished example" });
  fireEvent.click(done);
  expect(opened).toHaveBeenCalledWith("t-1");
  expect(loadOwnedThreads()).toEqual([]);
});
