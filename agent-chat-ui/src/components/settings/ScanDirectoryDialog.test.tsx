import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { AddScanDirResponse } from "@/lib/tool-registry/setup";
import { ScanDirectoryDialog } from "./ScanDirectoryDialog";

afterEach(() => {
  cleanup();
});

describe("ScanDirectoryDialog", () => {
  it("removes link-in-place checkbox, adopts matched candidates directly, and provides inline Use Local Version action on mismatch", async () => {
    const onScan = vi.fn().mockResolvedValue({
      root: "/opt/proteomics",
      candidates: [
        {
          tool: "msfragger",
          version: "4.4",
          path: "/opt/proteomics/MSFragger-4.4.jar",
          sha256_matched: true,
          already_installed: false,
        },
        {
          tool: "diann",
          version: "2.1.0",
          path: "/opt/proteomics/diann-old",
          sha256_matched: false,
          already_installed: false,
        },
        {
          tool: "ionquant",
          version: "1.11.0",
          path: "/opt/proteomics/IonQuant.jar",
          sha256_matched: true,
          already_installed: true,
        },
      ],
      scanned_entries: 42,
      truncated: false,
      timed_out: false,
    });
    const onAdopt = vi.fn(async (name: string, req: { path: string; allow_unverified_version?: boolean }) => ({
      ok: true as const,
      tool: name,
      path: req.path,
      sha256: "abc",
      sha256_matched: !req.allow_unverified_version,
      custom_version: Boolean(req.allow_unverified_version),
      registered_tools: [name],
    }));

    render(
      <ScanDirectoryDialog
        open
        onScan={onScan}
        onAdopt={onAdopt}
        onClose={vi.fn()}
      />,
    );

    fireEvent.change(screen.getByTestId("scan-dir-input"), { target: { value: "/opt/proteomics" } });
    fireEvent.click(screen.getByTestId("scan-dir-submit"));

    await screen.findByTestId("scan-results");
    expect(onScan).toHaveBeenCalledWith({ path: "/opt/proteomics" });

    // No confusing link-in-place checkbox or vendor reader library wall.
    expect(screen.queryByTestId("scan-link-in-place")).toBeNull();
    expect(screen.queryByTestId("scan-accept-licenses")).toBeNull();

    // Status pills for matched, mismatch, installed.
    expect(screen.getByTestId("scan-candidate-status-msfragger")).toHaveAttribute("data-status", "matched");
    expect(screen.getByTestId("scan-candidate-status-diann")).toHaveAttribute("data-status", "mismatch");
    expect(screen.getByTestId("scan-candidate-status-ionquant")).toHaveAttribute("data-status", "installed");

    // Mismatch candidate has inline "Use Local Version" button instead of a disabled checkbox.
    expect(screen.queryByTestId("scan-candidate-check-diann")).toBeNull();
    fireEvent.click(screen.getByTestId("scan-use-local-diann"));
    await waitFor(() =>
      expect(onAdopt).toHaveBeenCalledWith("diann", {
        path: "/opt/proteomics/diann-old",
        allow_unverified_version: true,
      }),
    );

    // Matched candidate is pre-selected and adopted directly via "Enable Selected Tools".
    const adoptBtn = screen.getByTestId("scan-adopt-selected") as HTMLButtonElement;
    expect(adoptBtn.disabled).toBe(false);
    fireEvent.click(adoptBtn);
    await waitFor(() =>
      expect(onAdopt).toHaveBeenCalledWith("msfragger", {
        path: "/opt/proteomics/MSFragger-4.4.jar",
      }),
    );
  });

  it("renders persisted scan dirs manager and clears stale results on remove", async () => {
    const onAddCustomScanDir = vi.fn().mockResolvedValue({
      default_dirs: ["/opt"],
      custom_dirs: ["/opt/extra"],
      scan: {
        root: "/opt/extra",
        candidates: [
          {
            tool: "msfragger",
            version: "4.4",
            path: "/opt/extra/MSFragger-4.4.jar",
            sha256_matched: true,
            already_installed: false,
          },
        ],
        scanned_entries: 3,
        truncated: false,
        timed_out: false,
      },
    });
    const onRemoveCustomScanDir = vi.fn().mockResolvedValue({
      default_dirs: ["/opt"],
      custom_dirs: [],
    });

    render(
      <ScanDirectoryDialog
        open
        defaultDirs={["/opt"]}
        customDirs={["/opt/extra"]}
        onScan={vi.fn()}
        onAdopt={vi.fn()}
        onAddCustomScanDir={onAddCustomScanDir}
        onRemoveCustomScanDir={onRemoveCustomScanDir}
        onClose={vi.fn()}
      />,
    );

    expect(screen.getByTestId("scan-default-dirs")).toHaveTextContent("/opt");
    expect(screen.getByTestId("scan-custom-dirs")).toHaveTextContent("/opt/extra");

    fireEvent.change(screen.getByTestId("scan-custom-dir-input"), { target: { value: "/opt/extra" } });
    fireEvent.click(screen.getByTestId("scan-custom-dir-add"));
    expect(await screen.findByTestId("scan-results")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("scan-custom-dir-remove-0"));
    await waitFor(() => expect(onRemoveCustomScanDir).toHaveBeenCalledWith("/opt/extra"));
    await waitFor(() => expect(screen.queryByTestId("scan-results")).toBeNull());
  });

  it("ignores late onScanResult after dialog closes so the next reopen starts clean", async () => {
    let resolveAdd: ((v: AddScanDirResponse) => void) | null = null;
    const onAddCustomScanDir = vi.fn(
      () =>
        new Promise<AddScanDirResponse>((resolve) => {
          resolveAdd = resolve;
        }),
    );

    const view = render(
      <ScanDirectoryDialog
        open
        defaultDirs={["/opt"]}
        customDirs={[]}
        onScan={vi.fn()}
        onAdopt={vi.fn()}
        onAddCustomScanDir={onAddCustomScanDir}
        onRemoveCustomScanDir={vi.fn().mockResolvedValue({ default_dirs: ["/opt"], custom_dirs: [] })}
        onClose={vi.fn()}
      />,
    );

    fireEvent.change(screen.getByTestId("scan-custom-dir-input"), { target: { value: "/opt/slow" } });
    fireEvent.click(screen.getByTestId("scan-custom-dir-add"));
    await waitFor(() => expect(resolveAdd).not.toBeNull());

    // Close dialog before slow scan finishes, then rapidly reopen BEFORE the late response arrives (ABA race).
    view.rerender(
      <ScanDirectoryDialog
        open={false}
        defaultDirs={["/opt"]}
        customDirs={[]}
        onScan={vi.fn()}
        onAdopt={vi.fn()}
        onAddCustomScanDir={onAddCustomScanDir}
        onRemoveCustomScanDir={vi.fn().mockResolvedValue({ default_dirs: ["/opt"], custom_dirs: [] })}
        onClose={vi.fn()}
      />,
    );
    view.rerender(
      <ScanDirectoryDialog
        open
        defaultDirs={["/opt"]}
        customDirs={[]}
        onScan={vi.fn()}
        onAdopt={vi.fn()}
        onAddCustomScanDir={onAddCustomScanDir}
        onRemoveCustomScanDir={vi.fn().mockResolvedValue({ default_dirs: ["/opt"], custom_dirs: [] })}
        onClose={vi.fn()}
      />,
    );

    // Late response from prior open session arrives after reopen -> must still be ignored.
    resolveAdd!({
      default_dirs: ["/opt"],
      custom_dirs: ["/opt/slow"],
      scan: {
        root: "/opt/slow",
        candidates: [
          {
            tool: "msfragger",
            version: "4.4",
            path: "/opt/slow/MSFragger-4.4.jar",
            sha256_matched: true,
            already_installed: false,
          },
        ],
        scanned_entries: 1,
        truncated: false,
        timed_out: false,
      },
    });
    await new Promise((r) => setTimeout(r, 20));

    expect(screen.queryByTestId("scan-results")).toBeNull();
  });
});
