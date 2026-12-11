import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ComponentProps } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  ToolSetupError,
  type RestrictedToolCatalogSpec,
  type ToolTaskSnapshot,
} from "@/lib/tool-registry/setup";
import { GuidedBatchCard } from "./GuidedBatchCard";

afterEach(() => {
  cleanup();
});

const tool = (name: string, version: string): RestrictedToolCatalogSpec => ({
  name,
  version,
  acquire: "nesvilab_upgrader",
  requires: ["java21"],
  license_url: `https://vendor.example.org/${name}/license.pdf`,
  official_url: `https://vendor.example.org/${name}/`,
  download_url: null,
  register_url: null,
  endpoint: `https://vendor.example.org/${name}/upgrader/`,
  agreements: [],
  allowed_download_hosts: ["vendor.example.org"],
  installed: false,
  installed_version: null,
  binary_path: null,
  linked: false,
});

const TOOLS = [tool("msfragger", "4.4"), tool("ionquant", "1.11.20")];

const step = (suite: string, version: string) => ({
  suite_id: suite,
  version,
  source: "manual",
  download_url: `https://vendor.example.org/${suite}/download`,
  license_url: `https://vendor.example.org/${suite}/license.pdf`,
  instructions: `Download ${suite} after accepting the license.`,
  expected_file: `${suite}-${version}.zip`,
  expected_sha256: null,
});

const awaitingTask = (id: string, suites: Array<[string, string]>): ToolTaskSnapshot => ({
  task_id: id,
  kind: "pack_acquire",
  targets: suites.map(([s, v]) => `${s}@${v}`),
  status: "awaiting_user",
  stage: "awaiting_user",
  downloaded_bytes: 0,
  total_bytes: null,
  message: "setup.task.awaitingUser",
  error_code: null,
  next_step: "Download each program from its page after accepting its license, then name the files.",
  official_url: null,
  license_url: null,
  result: null,
  created_at: "",
  updated_at: "",
  finished_at: null,
  awaiting_reason: "manual_download_and_license",
  awaiting_payload: { suites: suites.map(([s, v]) => step(s, v)) },
});

type Overrides = Partial<ComponentProps<typeof GuidedBatchCard>>;

const renderCard = (over: Overrides = {}) => {
  const props = {
    tools: TOOLS,
    tasks: [] as ToolTaskSnapshot[],
    onStartGuided: vi.fn(async (suites: string[]) => awaitingTask("t-new", suites.map((s) => [s, "1"]))),
    onResumeGuided: vi.fn(async (taskId: string) => ({ ...awaitingTask(taskId, []), status: "running" as const })),
    onCancelTask: vi.fn(async (taskId: string) => ({ ...awaitingTask(taskId, []), status: "cancelled" as const })),
    ...over,
  };
  return { props, view: render(<GuidedBatchCard {...props} />) };
};

describe("GuidedBatchCard (guided acquisition)", () => {
  it("opens one guided task for the selected tools and never asks for a profile or a code", async () => {
    const onBusyChange = vi.fn();
    const { props } = renderCard({ onBusyChange });
    expect(screen.queryByTestId("guided-batch-email")).toBeNull();
    expect(screen.queryByTestId("guided-batch-request-codes")).toBeNull();

    fireEvent.click(screen.getByTestId("guided-batch-tool-ionquant").querySelector("input")!);
    fireEvent.click(screen.getByTestId("guided-start"));

    await waitFor(() => expect(props.onStartGuided).toHaveBeenCalledWith(["msfragger"]));
    expect(onBusyChange).toHaveBeenCalledWith(true);
    await waitFor(() => expect(onBusyChange).toHaveBeenLastCalledWith(false));
  });

  it("shows a waiting task's steps and resumes only once every program is named and the license accepted", async () => {
    const task = awaitingTask("t-1", [["msfragger", "4.4"], ["ionquant", "1.11.20"]]);
    const { props } = renderCard({ tasks: [task] });

    const panel = screen.getByTestId("guided-task-t-1");
    expect(panel).toHaveTextContent("msfragger-4.4.zip");
    expect(screen.getByTestId("guided-download-t-1-msfragger")).toHaveAttribute(
      "href",
      "https://vendor.example.org/msfragger/download",
    );
    expect(screen.getByTestId("guided-license-t-1-ionquant")).toHaveAttribute(
      "href",
      "https://vendor.example.org/ionquant/license.pdf",
    );
    // Every tool of the card is already in a waiting task, so no second task can be opened for it.
    expect(screen.queryByTestId("guided-start")).toBeNull();

    const resume = screen.getByTestId("guided-resume-t-1") as HTMLButtonElement;
    expect(resume.disabled).toBe(true);
    fireEvent.change(screen.getByTestId("guided-path-t-1-msfragger"), { target: { value: " /opt/MSFragger-4.4.jar " } });
    fireEvent.change(screen.getByTestId("guided-path-t-1-ionquant"), { target: { value: "/opt/IonQuant.jar" } });
    expect(resume.disabled).toBe(true);
    fireEvent.click(screen.getByTestId("guided-accept-t-1"));
    expect(resume.disabled).toBe(false);
    fireEvent.click(resume);

    await waitFor(() =>
      expect(props.onResumeGuided).toHaveBeenCalledWith("t-1", {
        paths_by_suite: { msfragger: "/opt/MSFragger-4.4.jar", ionquant: "/opt/IonQuant.jar" },
        accepted_license: true,
      }),
    );
  });

  it("offers the remaining tools while another tool waits, cancels through the API and shows refusals", async () => {
    const task = awaitingTask("t-2", [["msfragger", "4.4"]]);
    const onResumeGuided = vi.fn(async () => {
      throw new ToolSetupError("refused", { status: 422, errorCode: "INVALID_PATH", message: "Not a program file." });
    });
    const { props } = renderCard({ tasks: [task], onResumeGuided });

    expect(screen.queryByTestId("guided-batch-tool-msfragger")).toBeNull();
    expect(screen.getByTestId("guided-batch-tool-ionquant")).toBeInTheDocument();

    fireEvent.change(screen.getByTestId("guided-path-t-2-msfragger"), { target: { value: "/etc/passwd" } });
    fireEvent.click(screen.getByTestId("guided-accept-t-2"));
    fireEvent.click(screen.getByTestId("guided-resume-t-2"));
    expect(await screen.findByTestId("guided-error-t-2")).toHaveTextContent("Not a program file.");

    fireEvent.click(screen.getByTestId("guided-cancel-t-2"));
    await waitFor(() => expect(props.onCancelTask).toHaveBeenCalledWith("t-2"));
  });

  it("renders the unverified local version and adopts it", async () => {
    let resolveAdopt: (() => void) | null = null;
    const onAdoptRestricted = vi.fn(
      () =>
        new Promise((resolve) => {
          resolveAdopt = () =>
            resolve({
              ok: true,
              tool: "msfragger",
              path: "/opt/lab/MSFragger-4.0.jar",
              sha256: "abc",
              sha256_matched: false,
              custom_version: true,
              registered_tools: ["msfragger"],
            });
        }),
    );
    const onBusyChange = vi.fn();
    renderCard({
      tools: [{ ...TOOLS[0], host_mismatch_path: "/opt/lab/MSFragger-4.0.jar" }],
      onAdoptRestricted: onAdoptRestricted as never,
      onBusyChange,
    });

    expect(screen.getByTestId("guided-batch-mismatch-path-msfragger")).toHaveTextContent("/opt/lab/MSFragger-4.0.jar");
    fireEvent.click(screen.getByTestId("wizard-use-local-msfragger"));
    expect(onBusyChange).toHaveBeenCalledWith(true);
    expect(onAdoptRestricted).toHaveBeenCalledWith("msfragger", {
      path: "/opt/lab/MSFragger-4.0.jar",
      allow_unverified_version: true,
    });
    resolveAdopt!();
    await waitFor(() => expect(onBusyChange).toHaveBeenLastCalledWith(false));
  });
});
