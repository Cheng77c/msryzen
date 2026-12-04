import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type {
  AcademicProfile,
  CatalogModuleSpec,
  RestrictedToolCatalogSpec,
  ToolTaskSnapshot,
} from "@/lib/tool-registry/setup";
import type { BatchNesvilabCodesResponse } from "@/lib/tool-registry/setup-adopt";
import { NesvilabBatchCard } from "./NesvilabBatchCard";

afterEach(() => {
  cleanup();
});

const NESVILAB_TOOLS: RestrictedToolCatalogSpec[] = [
  {
    name: "msfragger",
    version: "4.4",
    acquire: "nesvilab_upgrader",
    requires: ["java21"],
    license_url: "https://msfragger-upgrader.nesvilab.org/msfragger/LICENSE-ACADEMIC.pdf",
    official_url: "https://msfragger.nesvilab.org/",
    download_url: null,
    register_url: null,
    endpoint: "https://msfragger-upgrader.nesvilab.org/upgrader/",
    agreements: [
      {
        id: "academic",
        field: "transfer",
        value: "academic",
        label: "MSFragger Academic License",
        url: "https://msfragger-upgrader.nesvilab.org/msfragger/LICENSE-ACADEMIC.pdf",
      },
      {
        id: "thermo_raw",
        field: "agreement2",
        value: "true",
        label: "Thermo Raw File Reader License",
        url: "https://msfragger-upgrader.nesvilab.org/msfragger/RawFileRdr.pdf",
      },
    ],
    allowed_download_hosts: ["msfragger-upgrader.nesvilab.org"],
    installed: false,
    installed_version: null,
    binary_path: null,
    linked: false,
  },
  {
    name: "ionquant",
    version: "1.11.20",
    acquire: "nesvilab_upgrader",
    requires: ["java21"],
    license_url: "https://msfragger-upgrader.nesvilab.org/ionquant/LICENSE-ACADEMIC.pdf",
    official_url: "https://ionquant.nesvilab.org/",
    download_url: null,
    register_url: null,
    endpoint: "https://msfragger-upgrader.nesvilab.org/ionquant/",
    agreements: [
      {
        id: "academic",
        field: "transfer",
        value: "academic",
        label: "IonQuant Academic License",
        url: "https://msfragger-upgrader.nesvilab.org/ionquant/LICENSE-ACADEMIC.pdf",
      },
      {
        id: "thermo_raw",
        field: "agreement2",
        value: "true",
        label: "Thermo Raw File Reader License",
        url: "https://msfragger-upgrader.nesvilab.org/msfragger/RawFileRdr.pdf",
      },
    ],
    allowed_download_hosts: ["msfragger-upgrader.nesvilab.org"],
    installed: false,
    installed_version: null,
    binary_path: null,
    linked: false,
  },
];

const SAVED_PROFILE: AcademicProfile = {
  first_name: "Ada",
  last_name: "Lovelace",
  email: "ada@example.org",
  institution: "Example Institute",
};

const MODULES: CatalogModuleSpec[] = [];

const makeRunningTask = (tool: string): ToolTaskSnapshot => ({
  task_id: `task-${tool}`,
  kind: "restricted_acquire",
  targets: [tool],
  status: "running",
  stage: "downloading",
  downloaded_bytes: 0,
  total_bytes: 1000,
  message: "Downloading",
  error_code: null,
  next_step: null,
  official_url: null,
  license_url: null,
  result: null,
  created_at: "",
  updated_at: "",
  finished_at: null,
});

describe("NesvilabBatchCard", () => {
  it("prefills profile, deduplicates identical agreements without pre-checking, handles partial code failure, and downloads sequentially", async () => {
    const onRequestBatchCodes = vi.fn(
      async (): Promise<BatchNesvilabCodesResponse> => ({
        ok: false,
        email: "ada@example.org",
        results: [
          { tool: "msfragger", ok: true, message: "Verification email sent" },
          { tool: "ionquant", ok: false, error_code: "UPSTREAM_ERROR", message: "Temporary upstream failure" },
        ],
      }),
    );
    const events: string[] = [];
    const onAcquireRestricted = vi.fn(async (name: string) => {
      events.push(`acquire:${name}`);
      return makeRunningTask(name);
    });
    const waitForTask = vi.fn(async (taskId: string) => {
      events.push(`wait:${taskId}`);
      return { ...makeRunningTask(taskId), task_id: taskId, status: "completed" as const, stage: "done" as const };
    });

    render(
      <NesvilabBatchCard
        tools={NESVILAB_TOOLS}
        modules={MODULES}
        academicProfile={SAVED_PROFILE}
        onRequestBatchCodes={onRequestBatchCodes}
        onAcquireRestricted={onAcquireRestricted}
        waitForTask={waitForTask}
      />,
    );

    // Single profile form prefilled from saved academicProfile.
    expect((screen.getByTestId("nesvilab-batch-first-name") as HTMLInputElement).value).toBe("Ada");
    expect((screen.getByTestId("nesvilab-batch-email") as HTMLInputElement).value).toBe("ada@example.org");

    // Deduplicated agreements: 2 distinct academic PDFs + 1 shared Thermo PDF = 3 checkboxes (NOT 4), none pre-checked.
    const agreementBoxes = screen
      .getByTestId("nesvilab-batch-agreements")
      .querySelectorAll<HTMLInputElement>('input[type="checkbox"]');
    expect(agreementBoxes).toHaveLength(3);
    for (const box of agreementBoxes) {
      expect(box.checked).toBe(false);
    }

    const sendBtn = screen.getByTestId("nesvilab-batch-request-codes") as HTMLButtonElement;
    expect(sendBtn.disabled).toBe(true);

    // Check every deduplicated agreement -> button unlocks.
    for (const box of agreementBoxes) {
      fireEvent.click(box);
    }
    expect(sendBtn.disabled).toBe(false);

    // Request batch codes once for both selected tools.
    fireEvent.click(sendBtn);
    await waitFor(() => expect(onRequestBatchCodes).toHaveBeenCalledTimes(1));
    expect(onRequestBatchCodes).toHaveBeenCalledWith({
      tools: ["msfragger", "ionquant"],
      profile: SAVED_PROFILE,
      accepted_agreements: {
        msfragger: ["academic", "thermo_raw"],
        ionquant: ["academic", "thermo_raw"],
      },
      save_profile: true,
    });

    // Partial failure: msfragger gets code input, ionquant shows clear error message.
    const msfCodeInput = await screen.findByTestId("nesvilab-batch-code-msfragger");
    expect(screen.getByTestId("nesvilab-batch-code-error-ionquant")).toHaveTextContent(
      "Temporary upstream failure",
    );
    expect(screen.queryByTestId("nesvilab-batch-code-ionquant")).toBeNull();

    const downloadBtn = screen.getByTestId("nesvilab-batch-download-all") as HTMLButtonElement;
    expect(downloadBtn.disabled).toBe(true);

    fireEvent.change(msfCodeInput, { target: { value: "CODE-MSF-123" } });
    expect(downloadBtn.disabled).toBe(false);

    fireEvent.click(downloadBtn);
    await waitFor(() => expect(events).toEqual(["acquire:msfragger", "wait:task-msfragger"]));
    expect(onAcquireRestricted).toHaveBeenCalledWith(
      "msfragger",
      expect.objectContaining({
        mode: "nesvilab_upgrader",
        action: "download",
        verification_code: "CODE-MSF-123",
        accepted_agreements: ["academic", "thermo_raw"],
      }),
    );
  });

  it("downloads multiple tools sequentially, stops batch on cancel, and aborts pending wait on unmount", async () => {
    const onRequestBatchCodes = vi.fn(
      async (): Promise<BatchNesvilabCodesResponse> => ({
        ok: true,
        email: "ada@example.org",
        results: [
          { tool: "msfragger", ok: true, message: "Sent" },
          { tool: "ionquant", ok: true, message: "Sent" },
        ],
      }),
    );

    // Case 1: cancel stops batch before second tool.
    const onAcquireCancel = vi.fn(async (name: string) => makeRunningTask(name));
    const waitCancel = vi.fn(async (taskId: string) => ({
      ...makeRunningTask(taskId),
      task_id: taskId,
      status: "cancelled" as const,
      stage: "cancelled" as const,
    }));

    const firstView = render(
      <NesvilabBatchCard
        tools={NESVILAB_TOOLS}
        modules={MODULES}
        academicProfile={SAVED_PROFILE}
        onRequestBatchCodes={onRequestBatchCodes}
        onAcquireRestricted={onAcquireCancel}
        waitForTask={waitCancel}
      />,
    );

    for (const box of screen
      .getByTestId("nesvilab-batch-agreements")
      .querySelectorAll<HTMLInputElement>('input[type="checkbox"]')) {
      fireEvent.click(box);
    }
    fireEvent.click(screen.getByTestId("nesvilab-batch-request-codes"));
    const msfInput1 = await screen.findByTestId("nesvilab-batch-code-msfragger");
    const iqInput1 = screen.getByTestId("nesvilab-batch-code-ionquant");
    fireEvent.change(msfInput1, { target: { value: "C1" } });
    fireEvent.change(iqInput1, { target: { value: "C2" } });
    fireEvent.click(screen.getByTestId("nesvilab-batch-download-all"));

    await waitFor(() => expect(waitCancel).toHaveBeenCalledTimes(1));
    expect(onAcquireCancel).toHaveBeenCalledTimes(1);
    expect(onAcquireCancel).toHaveBeenCalledWith("msfragger", expect.anything());
    firstView.unmount();

    // Case 2: unmount aborts pending wait signal and never starts second tool.
    let capturedSignal: AbortSignal | undefined;
    let resolveWait: ((v: ToolTaskSnapshot) => void) | null = null;
    const onAcquireUnmount = vi.fn(async (name: string) => makeRunningTask(name));
    const waitUnmount = vi.fn((_taskId: string, signal?: AbortSignal) => {
      capturedSignal = signal;
      return new Promise<ToolTaskSnapshot>((resolve) => {
        resolveWait = resolve;
      });
    });

    const secondView = render(
      <NesvilabBatchCard
        tools={NESVILAB_TOOLS}
        modules={MODULES}
        academicProfile={SAVED_PROFILE}
        onRequestBatchCodes={onRequestBatchCodes}
        onAcquireRestricted={onAcquireUnmount}
        waitForTask={waitUnmount}
      />,
    );

    for (const box of screen
      .getByTestId("nesvilab-batch-agreements")
      .querySelectorAll<HTMLInputElement>('input[type="checkbox"]')) {
      fireEvent.click(box);
    }
    fireEvent.click(screen.getByTestId("nesvilab-batch-request-codes"));
    fireEvent.change(await screen.findByTestId("nesvilab-batch-code-msfragger"), { target: { value: "C1" } });
    fireEvent.change(screen.getByTestId("nesvilab-batch-code-ionquant"), { target: { value: "C2" } });
    fireEvent.click(screen.getByTestId("nesvilab-batch-download-all"));

    await waitFor(() => expect(waitUnmount).toHaveBeenCalledTimes(1));
    expect(capturedSignal?.aborted).toBe(false);

    secondView.unmount();
    expect(capturedSignal?.aborted).toBe(true);
    resolveWait!({ ...makeRunningTask("msfragger"), status: "completed", stage: "done" });
    await new Promise((r) => setTimeout(r, 20));
    expect(onAcquireUnmount).toHaveBeenCalledTimes(1);
  });

  it("renders unverified status pill, path, compatibility note, and toggles onBusyChange for mismatched Nesvilab tool", async () => {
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
              registered_tools: ["msfragger-closed"],
            });
        }),
    );
    const onBusyChange = vi.fn();
    const mismatchTool = {
      ...NESVILAB_TOOLS[0],
      host_mismatch_path: "/opt/lab/MSFragger-4.0.jar",
    };

    render(
      <NesvilabBatchCard
        tools={[mismatchTool]}
        modules={MODULES}
        academicProfile={null}
        onRequestBatchCodes={vi.fn()}
        onAcquireRestricted={vi.fn()}
        onAdoptRestricted={onAdoptRestricted as never}
        onBusyChange={onBusyChange}
      />,
    );

    expect(screen.getByTestId("nesvilab-mismatch-status-msfragger")).toBeInTheDocument();
    expect(screen.getByTestId("nesvilab-mismatch-path-msfragger")).toHaveTextContent(
      "/opt/lab/MSFragger-4.0.jar",
    );
    expect(screen.getByTestId("nesvilab-mismatch-note-msfragger")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("wizard-use-local-msfragger"));
    expect(onBusyChange).toHaveBeenCalledWith(true);
    expect(onAdoptRestricted).toHaveBeenCalledWith("msfragger", {
      path: "/opt/lab/MSFragger-4.0.jar",
      allow_unverified_version: true,
    });

    resolveAdopt!();
    await waitFor(() => expect(onBusyChange).toHaveBeenLastCalledWith(false));
  });

  it("syncs late-arriving academicProfile into untouched fields and skips already-completed tools on retry", async () => {
    const onRequestBatchCodes = vi.fn(
      async (): Promise<BatchNesvilabCodesResponse> => ({
        ok: true,
        email: "ada@example.org",
        results: [
          { tool: "msfragger", ok: true, message: "Sent" },
          { tool: "ionquant", ok: true, message: "Sent" },
        ],
      }),
    );
    let ionquantAttempt = 0;
    const onAcquireRestricted = vi.fn(async (name: string) => makeRunningTask(name));
    const waitForTask = vi.fn(async (taskId: string) => {
      if (taskId === "task-ionquant" && ionquantAttempt === 0) {
        ionquantAttempt += 1;
        return { ...makeRunningTask("ionquant"), status: "failed" as const, stage: "error" as const, message: "Bad code" };
      }
      return { ...makeRunningTask(taskId), task_id: taskId, status: "completed" as const, stage: "done" as const };
    });

    const view = render(
      <NesvilabBatchCard
        tools={NESVILAB_TOOLS}
        modules={MODULES}
        academicProfile={null}
        onRequestBatchCodes={onRequestBatchCodes}
        onAcquireRestricted={onAcquireRestricted}
        waitForTask={waitForTask}
      />,
    );

    // User types first name before late profile loads; untouched fields should still sync from late profile.
    fireEvent.change(screen.getByTestId("nesvilab-batch-first-name"), { target: { value: "Grace" } });
    view.rerender(
      <NesvilabBatchCard
        tools={NESVILAB_TOOLS}
        modules={MODULES}
        academicProfile={SAVED_PROFILE}
        onRequestBatchCodes={onRequestBatchCodes}
        onAcquireRestricted={onAcquireRestricted}
        waitForTask={waitForTask}
      />,
    );
    expect((screen.getByTestId("nesvilab-batch-first-name") as HTMLInputElement).value).toBe("Grace");
    expect((screen.getByTestId("nesvilab-batch-email") as HTMLInputElement).value).toBe("ada@example.org");

    for (const box of screen
      .getByTestId("nesvilab-batch-agreements")
      .querySelectorAll<HTMLInputElement>('input[type="checkbox"]')) {
      fireEvent.click(box);
    }
    fireEvent.click(screen.getByTestId("nesvilab-batch-request-codes"));
    fireEvent.change(await screen.findByTestId("nesvilab-batch-code-msfragger"), { target: { value: "C1" } });
    fireEvent.change(screen.getByTestId("nesvilab-batch-code-ionquant"), { target: { value: "BAD" } });
    fireEvent.click(screen.getByTestId("nesvilab-batch-download-all"));

    await waitFor(() => expect(onAcquireRestricted).toHaveBeenCalledTimes(2));

    // Retry with fixed IonQuant code -> must NOT re-download already-completed MSFragger.
    fireEvent.change(screen.getByTestId("nesvilab-batch-code-ionquant"), { target: { value: "GOOD" } });
    fireEvent.click(screen.getByTestId("nesvilab-batch-download-all"));
    await waitFor(() => expect(onAcquireRestricted).toHaveBeenCalledTimes(3));
    expect(onAcquireRestricted).toHaveBeenLastCalledWith("ionquant", expect.objectContaining({ verification_code: "GOOD" }));
  });
});
