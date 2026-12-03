import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { LangProvider } from "@/i18n";
import { WorkspaceBadge } from "./workspace-badge";
import { WorkspaceGate } from "./workspace-gate";

vi.mock("./file-tree-browser", () => ({
  FileTreeBrowser: () => <div data-testid="global-file-browser" />,
}));

afterEach(cleanup);

describe("Demo mode WorkspaceGate and WorkspaceBadge", () => {
  it("WorkspaceGate in demoMode offers creating personal workspace without exposing global project picker", async () => {
    const onCreateWorkspace = vi.fn(async () => {});
    const onSelect = vi.fn(async () => {});
    const user = userEvent.setup();

    render(
      <LangProvider>
        <WorkspaceGate onSelect={onSelect} demoMode onCreateWorkspace={onCreateWorkspace} />
      </LangProvider>,
    );

    expect(screen.queryByRole("button", { name: "选择项目" })).toBeNull();
    const createBtn = screen.getByRole("button", { name: "创建本次对话的工作区" });
    await user.click(createBtn);

    expect(onCreateWorkspace).toHaveBeenCalledTimes(1);
    expect(screen.queryByTestId("global-file-browser")).toBeNull();
  });

  it("WorkspaceGate displays server refusal if creating personal workspace fails", async () => {
    const onCreateWorkspace = vi.fn(async () => {
      throw new Error("当前已达工作区数量上限");
    });
    const user = userEvent.setup();

    render(
      <LangProvider>
        <WorkspaceGate onSelect={async () => {}} demoMode onCreateWorkspace={onCreateWorkspace} />
      </LangProvider>,
    );

    await user.click(screen.getByRole("button", { name: "创建本次对话的工作区" }));
    expect(await screen.findByText(/当前已达工作区数量上限/)).toBeTruthy();
  });

  it("WorkspaceBadge in demoMode creates conversation workspace instead of opening global directory picker", async () => {
    const onCreateWorkspace = vi.fn(async () => {});
    const user = userEvent.setup();

    render(
      <LangProvider>
        <WorkspaceBadge workspace={null} onSelect={async () => {}} demoMode onCreateWorkspace={onCreateWorkspace} />
      </LangProvider>,
    );

    expect(screen.queryByTestId("global-file-browser")).toBeNull();
    await user.click(screen.getByRole("button", { name: /创建本次对话的工作区/ }));
    await waitFor(() => expect(onCreateWorkspace).toHaveBeenCalledTimes(1));
    expect(screen.queryByTestId("global-file-browser")).toBeNull();
  });

  it("WorkspaceBadge hides raw UUID for .studio-demo-workspaces and shows readable label", () => {
    const demoWs = "/w/.studio-demo-workspaces/84ab129f-5bb1-455a-a8b8-1ef63aa83751";
    render(
      <LangProvider>
        <WorkspaceBadge workspace={demoWs} onSelect={async () => {}} demoMode lockChange />
      </LangProvider>,
    );
    const chip = screen.getByTestId("workspace-chip");
    expect(chip.textContent).toContain("本次对话的工作区");
    expect(chip.textContent).not.toContain("84ab129f");
    expect(chip.getAttribute("title") ?? "").not.toContain(".studio-demo-workspaces");
  });
});
