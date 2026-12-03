import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { ProjectPicker } from "./ProjectPicker";
import { LangProvider } from "@/i18n";

vi.mock("@/providers/Thread", () => ({
  useThreads: () => ({ threads: [], listMeta: { projects: [] } }),
}));

afterEach(() => {
  cleanup();
  localStorage.clear();
});

it("offers a personal workspace in an empty demo and selects it", async () => {
  const create = vi.fn(async () => {});
  render(<ProjectPicker workspace={null} onSelect={vi.fn()} demoMode onCreateWorkspace={create} />);
  fireEvent.click(screen.getByTestId("project-picker"));
  fireEvent.click(screen.getByRole("menuitem", { name: "创建本次对话的工作区" }));
  await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
  cleanup();
  localStorage.setItem("td.lang", "en");
  render(<LangProvider><ProjectPicker workspace={null} onSelect={vi.fn()} demoMode onCreateWorkspace={create} /></LangProvider>);
  fireEvent.click(screen.getByTestId("project-picker"));
  fireEvent.click(screen.getByRole("menuitem", { name: "Create a workspace for this conversation" }));
  await waitFor(() => expect(create).toHaveBeenCalledTimes(2));
  cleanup();
  localStorage.removeItem("td.lang");
  render(<ProjectPicker workspace={null} onSelect={vi.fn()} demoMode={false} onCreateWorkspace={vi.fn()} />);
  fireEvent.click(screen.getByTestId("project-picker"));
  expect(screen.queryByRole("menuitem", { name: "创建本次对话的工作区" })).toBeNull();
});

it("displays readable name instead of UUID for .studio-demo-workspaces while preserving ordinary project names", async () => {
  const demoWs = "/w/.studio-demo-workspaces/84ab129f-5bb1-455a-a8b8-1ef63aa83751";
  const { container } = render(
    <ProjectPicker
      workspace={demoWs}
      onSelect={vi.fn()}
      demoMode
      onCreateWorkspace={vi.fn()}
    />,
  );
  const picker = screen.getByTestId("project-picker");
  expect(picker.textContent).toContain("本次对话的工作区");
  expect(container.textContent).not.toContain("84ab129f");
  expect(picker.getAttribute("aria-label")).not.toContain("84ab129f");
  expect(picker.getAttribute("title") ?? "").not.toContain(".studio-demo-workspaces");
  fireEvent.click(picker);
  expect(screen.getByRole("menuitemradio", { name: "本次对话的工作区" })).toBeInTheDocument();

  cleanup();
  localStorage.setItem("td.lang", "en");
  const { container: enContainer } = render(
    <LangProvider>
      <ProjectPicker
        workspace={demoWs}
        onSelect={vi.fn()}
        demoMode
        onCreateWorkspace={vi.fn()}
      />
    </LangProvider>,
  );
  const enPicker = await screen.findByTestId("project-picker");
  expect(enPicker.textContent).toContain("This conversation's workspace");
  expect(enContainer.textContent).not.toContain("84ab129f");

  // Non-demo ordinary workspace keeps its directory basename and full-path tooltip unchanged.
  cleanup();
  localStorage.removeItem("td.lang");
  render(
    <ProjectPicker
      workspace="/data/my-proteomics-project"
      onSelect={vi.fn()}
      demoMode={false}
      onCreateWorkspace={vi.fn()}
    />,
  );
  const ordinary = screen.getByTestId("project-picker");
  expect(ordinary.textContent).toContain("my-proteomics-project");
  expect(ordinary.getAttribute("title")).toBe("/data/my-proteomics-project");
});
