import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  ToolSetupError,
  type CatalogModuleSpec,
  type RestrictedToolCatalogSpec,
} from "@/lib/tool-registry/setup";
import { RestrictedAcquireDialog } from "./RestrictedAcquireDialog";

vi.mock("@/components/thread/file-tree-browser", () => ({
  FileTreeBrowser: ({
    container,
    onCancel,
  }: {
    container?: Element | null;
    onCancel: () => void;
  }) => {
    const insideDialog = Boolean(container && container.getAttribute("data-testid") === "restricted-acquire-dialog");
    return (
      <div data-testid="mock-file-browser" data-inside-dialog={String(insideDialog)}>
        <button type="button" onClick={onCancel}>
          close-picker
        </button>
      </div>
    );
  },
}));

afterEach(() => {
  cleanup();
});

const MODULES: CatalogModuleSpec[] = [
  {
    name: "java21",
    version: "21.0",
    digest: "j1",
    size_bytes: 120_000_000,
    depends: [],
    default: false,
    installed: false,
    vendor_licenses: ["thermo"],
    vendor_license_notices: {
      thermo: { summary: "Thermo RawFileReader SDK", copyright: "Copyright Thermo Fisher Scientific" },
    },
    tools: [],
  },
];

const MSFRAGGER: RestrictedToolCatalogSpec = {
  name: "msfragger",
  version: "4.4",
  acquire: "nesvilab_upgrader",
  requires: ["java21"],
  license_url: "https://msfragger.nesvilab.org/MSFragger-Academic-License.pdf",
  official_url: "https://msfragger.nesvilab.org/",
  download_url: null,
  register_url: null,
  endpoint: "https://msfragger-upgrader.nesvilab.org/upgrader/",
  agreements: [
    {
      id: "academic",
      field: "transfer",
      value: "true",
      label: "MSFragger Academic License",
      url: "https://msfragger.nesvilab.org/academic.pdf",
    },
    {
      id: "thermo",
      field: "thermo",
      value: "true",
      label: "Thermo RawFileReader Agreement",
      url: "https://msfragger.nesvilab.org/thermo.pdf",
    },
  ],
  allowed_download_hosts: ["msfragger-upgrader.nesvilab.org"],
  installed: false,
  installed_version: null,
  binary_path: null,
  linked: false,
};

const MAXQUANT: RestrictedToolCatalogSpec = {
  ...MSFRAGGER,
  name: "maxquant",
  version: "2.6.7.0",
  acquire: "url_or_import",
  requires: [],
  official_url: "https://www.maxquant.org/",
  register_url: "https://www.maxquant.org/download_asset/maxquant/latest",
  license_url: "https://www.maxquant.org/maxquant/license/",
  agreements: [],
};

const DIANN: RestrictedToolCatalogSpec = {
  ...MSFRAGGER,
  name: "diann",
  version: "2.1.0",
  acquire: "import",
  requires: [],
  official_url: "https://github.com/vdemichev/DiaNN",
  license_url: "https://github.com/vdemichev/DiaNN/blob/master/LICENSE.md",
  agreements: [],
};

describe("RestrictedAcquireDialog", () => {
  it("opens a guided task for a tool the user must download personally, without any code or profile", async () => {
    const onClose = vi.fn();
    const onAcquire = vi.fn();
    const onStartGuided = vi.fn().mockResolvedValue({ task_id: "g-1", status: "awaiting_user" });

    render(
      <RestrictedAcquireDialog
        tool={MSFRAGGER}
        modules={MODULES}
        onClose={onClose}
        onAcquire={onAcquire}
        onStartGuided={onStartGuided}
      />,
    );

    expect(screen.queryByTestId("nesvilab-email")).toBeNull();
    expect(screen.getByTestId("restricted-guided-desc")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("restricted-guided-start"));

    await waitFor(() => expect(onStartGuided).toHaveBeenCalledWith(["msfragger"]));
    expect(onClose).toHaveBeenCalledTimes(1);
    expect(onAcquire).not.toHaveBeenCalled();
  });

  it("supports MaxQuant temporary URL download with register link and explicit license checkbox", async () => {
    const onClose = vi.fn();
    const onAcquire = vi.fn().mockResolvedValue({ task_id: "t-mq" });

    render(
      <RestrictedAcquireDialog
        tool={MAXQUANT}
        modules={[]}
        onClose={onClose}
        onStartGuided={vi.fn()}
        onAcquire={onAcquire}
      />,
    );

    const regLink = screen.getByTestId("restricted-register-link");
    expect(regLink).toHaveAttribute("href", MAXQUANT.register_url);

    const submitBtn = screen.getByTestId("restricted-url-submit") as HTMLButtonElement;
    expect(submitBtn.disabled).toBe(true);

    fireEvent.change(screen.getByTestId("restricted-url-input"), {
      target: { value: "https://www.maxquant.org/download/MaxQuant_2.6.7.0.zip" },
    });
    expect(submitBtn.disabled).toBe(true);

    fireEvent.click(screen.getByTestId("restricted-accept-license"));
    expect(submitBtn.disabled).toBe(false);

    fireEvent.click(submitBtn);
    await waitFor(() => expect(onAcquire).toHaveBeenCalledTimes(1));
    expect(onAcquire).toHaveBeenCalledWith(
      "maxquant",
      expect.objectContaining({
        mode: "url",
        url: "https://www.maxquant.org/download/MaxQuant_2.6.7.0.zip",
        accepted_licenses: true,
      }),
    );
  });

  it("supports DIA-NN local import and in-place link toggle with actionable error display", async () => {
    const onClose = vi.fn();
    const onAcquire = vi
      .fn()
      .mockRejectedValueOnce(
        new ToolSetupError("refused", {
          status: 422,
          errorCode: "SHA256_MISMATCH",
          message: "Archive checksum mismatch",
          nextStep: "Download the matching release from the official page.",
          officialUrl: DIANN.official_url,
          licenseUrl: DIANN.license_url,
        }),
      )
      .mockResolvedValueOnce({ task_id: "t-diann" });

    render(
      <RestrictedAcquireDialog
        tool={DIANN}
        modules={[]}
        onClose={onClose}
        onStartGuided={vi.fn()}
        onAcquire={onAcquire}
      />,
    );

    const pathInput = screen.getByTestId("restricted-local-path");
    const linkToggle = screen.getByTestId("restricted-link-toggle") as HTMLInputElement;
    const licenseBox = screen.getByTestId("restricted-local-accept-license") as HTMLInputElement;
    const importBtn = screen.getByTestId("restricted-local-submit") as HTMLButtonElement;

    expect(licenseBox.checked).toBe(false);
    expect(importBtn.disabled).toBe(true);

    fireEvent.change(pathInput, { target: { value: "/opt/diann/diann-linux" } });
    fireEvent.click(licenseBox);
    if (!linkToggle.checked) fireEvent.click(linkToggle);
    expect(linkToggle.checked).toBe(true);

    // First submit triggers structured error with official link.
    fireEvent.click(importBtn);
    const errPanel = await screen.findByTestId("restricted-acquire-error");
    expect(errPanel).toHaveTextContent("SHA256_MISMATCH");
    expect(errPanel).toHaveTextContent("Archive checksum mismatch");
    expect(errPanel).toHaveTextContent("Download the matching release from the official page.");
    expect(screen.getByTestId("restricted-error-official-link")).toHaveAttribute("href", DIANN.official_url);

    // Toggle link off (copy mode) and retry.
    fireEvent.click(linkToggle);
    expect(linkToggle.checked).toBe(false);
    fireEvent.click(importBtn);
    await waitFor(() => expect(onAcquire).toHaveBeenCalledTimes(2));
    expect(onAcquire).toHaveBeenNthCalledWith(
      2,
      "diann",
      expect.objectContaining({
        mode: "local_path",
        path: "/opt/diann/diann-linux",
        link: false,
        accepted_licenses: true,
      }),
    );
  });

  it("portals FileTreeBrowser into DialogContent and intercepts Escape before closing dialog (P1-2)", () => {
    const onClose = vi.fn();
    render(
      <RestrictedAcquireDialog
        tool={DIANN}
        modules={[]}
        onClose={onClose}
        onStartGuided={vi.fn()}
        onAcquire={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByTestId("restricted-local-browse"));
    const picker = screen.getByTestId("mock-file-browser");
    expect(picker).toHaveAttribute("data-inside-dialog", "true");

    // Pressing Escape closes the picker first without closing the dialog.
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByTestId("mock-file-browser")).toBeNull();
    expect(onClose).not.toHaveBeenCalled();
  });
});
