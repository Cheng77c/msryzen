import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { ToolsCatalog } from "@/lib/tool-registry/setup";
import { SetupWizardDialog } from "./SetupWizardDialog";

afterEach(() => {
  cleanup();
});

const MANAGED_CATALOG: ToolsCatalog = {
  managed_install_available: true,
  product_version: "1.0.0",
  wizard_completed: false,
  discovery: {
    status: "ready",
    default_dirs: ["/opt", "/usr/local"],
    custom_dirs: ["/opt/proteomics"],
    runtimes: [
      { id: "java21", ready: true, path: "/usr/bin/java", version: "21.0.2", source: "system" },
      { id: "dotnet8", ready: false, path: null, version: null, source: null },
    ],
    open_tools: [
      { tool: "topfd", path: "/usr/local/bin/topfd", version: "1.7.0", source: "installed" },
      { tool: "philosopher", path: "/opt/fragpipe/philosopher", version: "5.1.0", source: "installed" },
    ],
    restricted_candidates: [
      {
        tool: "msfragger",
        version: "4.4",
        path: "/opt/proteomics/MSFragger-4.4.jar",
        sha256: "abc123",
        sha256_matched: true,
        already_installed: false,
      },
      {
        tool: "diann",
        version: "2.1.0",
        path: "/opt/proteomics/diann-old",
        sha256: "def456",
        sha256_matched: false,
        already_installed: false,
      },
    ],
  },
  scenarios: [
    {
      id: "topdown-default",
      modules: ["toppic", "raw-converter"],
      restricted: [],
      estimated_bytes: 300_000_000,
      required_tools: ["topfd", "toppic", "msconvert"],
      satisfied_tools: ["topfd"],
      missing_tools: ["toppic", "msconvert"],
      missing_modules: ["wine", "raw-converter", "toppic"],
    },
    {
      id: "bottomup-fragpipe",
      modules: ["java21", "fragpipe-open"],
      restricted: ["msfragger", "ionquant"],
      estimated_bytes: 120_000_000,
      required_tools: ["java21", "philosopher", "percolator", "msfragger", "ionquant"],
      satisfied_tools: ["java21", "philosopher", "msfragger"],
      missing_tools: ["percolator", "ionquant"],
      missing_modules: ["fragpipe-open"],
    },
    {
      id: "dia",
      modules: [],
      restricted: ["diann"],
      estimated_bytes: 0,
      required_tools: ["diann"],
      satisfied_tools: [],
      missing_tools: ["diann"],
      missing_modules: [],
    },
    {
      id: "bottomup-open",
      modules: ["java21"],
      restricted: [],
      estimated_bytes: 0,
      required_tools: ["java21"],
      satisfied_tools: ["java21"],
      missing_tools: [],
      missing_modules: [],
    },
  ],
  modules: [
    {
      name: "wine",
      version: "9.0",
      digest: "d1",
      size_bytes: 150_000_000,
      depends: [],
      default: true,
      installed: false,
      satisfied_by_host: false,
      vendor_licenses: ["thermo"],
      vendor_license_notices: {
        thermo: { summary: "Thermo RawFileReader SDK", copyright: "Copyright Thermo Fisher" },
      },
      tools: [],
    },
    {
      name: "raw-converter",
      version: "3.0",
      digest: "d2",
      size_bytes: 80_000_000,
      depends: ["wine"],
      default: true,
      installed: false,
      satisfied_by_host: false,
      vendor_licenses: [],
      vendor_license_notices: {},
      tools: [{ name: "msconvert", version: "3.0", license: "Apache-2.0" }],
    },
    {
      name: "toppic",
      version: "1.7",
      digest: "d3",
      size_bytes: 70_000_000,
      depends: [],
      default: true,
      installed: false,
      satisfied_by_host: false,
      vendor_licenses: [],
      vendor_license_notices: {},
      tools: [{ name: "toppic", version: "1.7", license: "Apache-2.0" }],
    },
    {
      name: "java21",
      version: "21.0",
      digest: "d4",
      size_bytes: 180_000_000,
      depends: [],
      default: false,
      installed: false,
      satisfied_by_host: true,
      host_tools_found: ["java21"],
      missing_tools: [],
      vendor_licenses: [],
      vendor_license_notices: {},
      tools: [],
    },
    {
      name: "fragpipe-open",
      version: "1.0",
      digest: "d5",
      size_bytes: 120_000_000,
      depends: ["java21"],
      default: false,
      installed: false,
      satisfied_by_host: false,
      host_tools_found: ["philosopher"],
      missing_tools: ["percolator"],
      vendor_licenses: [],
      vendor_license_notices: {},
      tools: [
        { name: "philosopher", version: "5.1", license: "Apache-2.0" },
        { name: "percolator", version: "3.6", license: "Apache-2.0" },
      ],
    },
  ],
  restricted: [
    {
      name: "msfragger",
      version: "4.4",
      acquire: "nesvilab_upgrader",
      requires: ["java21"],
      license_url: "https://msfragger.nesvilab.org/license.pdf",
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
          url: "https://msfragger.nesvilab.org/license.pdf",
        },
      ],
      allowed_download_hosts: ["msfragger-upgrader.nesvilab.org"],
      installed: false,
      installed_version: null,
      binary_path: null,
      linked: false,
      host_matched_path: "/opt/proteomics/MSFragger-4.4.jar",
      host_mismatch_path: null,
      host_usable: true,
    },
    {
      name: "ionquant",
      version: "1.11.20",
      acquire: "nesvilab_upgrader",
      requires: ["java21"],
      license_url: "https://ionquant.nesvilab.org/license.pdf",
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
          url: "https://ionquant.nesvilab.org/license.pdf",
        },
      ],
      allowed_download_hosts: ["msfragger-upgrader.nesvilab.org"],
      installed: false,
      installed_version: null,
      binary_path: null,
      linked: false,
      host_matched_path: null,
      host_mismatch_path: null,
      host_usable: false,
    },
    {
      name: "diann",
      version: "2.1.0",
      acquire: "import",
      requires: [],
      license_url: "https://github.com/vdemichev/DiaNN/blob/master/LICENSE.md",
      official_url: "https://github.com/vdemichev/DiaNN",
      download_url: null,
      register_url: null,
      endpoint: null,
      agreements: [],
      allowed_download_hosts: [],
      installed: false,
      installed_version: null,
      binary_path: null,
      linked: false,
      host_matched_path: null,
      host_mismatch_path: "/opt/proteomics/diann-old",
      host_usable: false,
    },
  ],
};

describe("SetupWizardDialog (3-step simplified flow)", () => {
  it("runs 3-step flow: Model (1/3) -> Scenarios + Collapsible Host Bar (2/3) -> Missing Items & Auto-Adopt (3/3)", async () => {
    const onInstallModules = vi.fn().mockResolvedValue({
      task_id: "t-install-1",
      kind: "module_install",
      targets: ["wine", "raw-converter", "toppic"],
      status: "queued",
      stage: "queued",
      downloaded_bytes: 0,
      total_bytes: 300_000_000,
      message: "Queued",
      error_code: null,
      next_step: null,
      official_url: null,
      license_url: null,
      result: null,
      created_at: "",
      updated_at: "",
      finished_at: null,
    });
    const onAdoptRestricted = vi.fn().mockResolvedValue({
      ok: true,
      tool: "diann",
      path: "/opt/proteomics/diann-old",
      sha256: "def456",
      sha256_matched: false,
      custom_version: true,
      registered_tools: ["diann"],
    });
    const onAdoptDetectedRestricted = vi.fn().mockResolvedValue({
      ok: true,
      adopted: [{ tool: "msfragger", path: "/opt/proteomics/MSFragger-4.4.jar", registered_tools: ["msfragger-closed"] }],
      skipped: [],
    });
    const onAddCustomScanDir = vi.fn().mockResolvedValue({
      default_dirs: ["/opt", "/usr/local"],
      custom_dirs: ["/opt/proteomics", "/opt/extra"],
      scan: { root: "/opt/extra", candidates: [], scanned_entries: 2, truncated: false, timed_out: false },
    });
    const onRemoveCustomScanDir = vi.fn().mockResolvedValue({
      default_dirs: ["/opt", "/usr/local"],
      custom_dirs: [],
    });
    const onRefreshDiscovery = vi.fn().mockResolvedValue({ status: "scanning" });
    const onCompleteWizard = vi.fn().mockResolvedValue(undefined);

    render(
      <SetupWizardDialog
        open
        catalog={MANAGED_CATALOG}
        academicProfile={null}
        modelUsable={false}
        tasks={[]}
        onOpenModelSettings={vi.fn()}
        onInstallModules={onInstallModules}
        onAcquireRestricted={vi.fn()}
        onAdoptRestricted={onAdoptRestricted}
        onAdoptDetectedRestricted={onAdoptDetectedRestricted}
        onRequestNesvilabBatchCodes={vi.fn()}
        onScanDirectory={vi.fn()}
        onAddCustomScanDir={onAddCustomScanDir}
        onRemoveCustomScanDir={onRemoveCustomScanDir}
        onRefreshDiscovery={onRefreshDiscovery}
        onCompleteWizard={onCompleteWizard}
        onClose={vi.fn()}
      />,
    );

    // Step 1 / 3: Model configuration.
    expect(screen.getByTestId("wizard-step-1")).toBeInTheDocument();
    expect(screen.getByTestId("wizard-step-indicator")).toHaveTextContent("1 / 3");
    fireEvent.click(screen.getByTestId("wizard-step1-skip"));

    // Step 2 / 3: Scenarios + compact host summary bar (collapsed by default).
    expect(screen.getByTestId("wizard-step-2")).toBeInTheDocument();
    expect(screen.getByTestId("wizard-step-indicator")).toHaveTextContent("2 / 3");
    expect(screen.getByTestId("host-discovery-summary")).toBeInTheDocument();
    expect(screen.queryByTestId("host-discovery-drawer")).toBeNull();

    // Expand host discovery drawer: verify detected runtimes/tools, NO link-in-place checkbox, 2-way mismatch exit, custom dirs.
    fireEvent.click(screen.getByTestId("host-discovery-toggle"));
    expect(screen.getByTestId("host-discovery-drawer")).toBeInTheDocument();
    expect(screen.getByTestId("discovery-runtime-java21")).toBeInTheDocument();
    expect(screen.getByTestId("discovery-open-tool-topfd")).toBeInTheDocument();
    expect(screen.getByTestId("discovery-restricted-msfragger")).toBeInTheDocument();
    expect(screen.queryByTestId("scan-link-in-place")).toBeNull();
    expect(screen.getByTestId("discovery-use-local-diann")).toBeInTheDocument();
    expect(screen.getByTestId("discovery-get-verified-diann")).toBeInTheDocument();

    // Click "Use Local Version" on mismatched DIA-NN.
    fireEvent.click(screen.getByTestId("discovery-use-local-diann"));
    await waitFor(() =>
      expect(onAdoptRestricted).toHaveBeenCalledWith("diann", {
        path: "/opt/proteomics/diann-old",
        allow_unverified_version: true,
      }),
    );

    // Custom scan dir add/remove and rescan work inside expanded drawer.
    fireEvent.click(screen.getByTestId("discovery-refresh-btn"));
    await waitFor(() => expect(onRefreshDiscovery).toHaveBeenCalledTimes(1));
    fireEvent.change(screen.getByTestId("scan-custom-dir-input"), { target: { value: "/opt/extra" } });
    fireEvent.click(screen.getByTestId("scan-custom-dir-add"));
    await waitFor(() => expect(onAddCustomScanDir).toHaveBeenCalledWith("/opt/extra"));
    fireEvent.click(screen.getByTestId("scan-custom-dir-remove-0"));
    await waitFor(() => expect(onRemoveCustomScanDir).toHaveBeenCalledWith("/opt/proteomics"));

    // Clean scenario card status badge (bottomup-open is all ready).
    expect(screen.getByTestId("wizard-scenario-status-bottomup-open")).toHaveAttribute("data-ready", "true");

    fireEvent.click(screen.getByTestId("wizard-next"));

    // Step 3 / 3: Vendor license gate -> install -> enter workbench auto-adopts host-matched tools.
    expect(screen.getByTestId("wizard-step-3")).toBeInTheDocument();
    expect(screen.getByTestId("wizard-step-indicator")).toHaveTextContent("3 / 3");
    expect(screen.getByTestId("wizard-auto-reused-note")).toHaveTextContent("MSFragger");

    const installBtn = screen.getByTestId("wizard-start-install") as HTMLButtonElement;
    expect(installBtn.disabled).toBe(true);
    const vendorBox = screen.getByTestId("wizard-vendor-license-thermo") as HTMLInputElement;
    expect(vendorBox.checked).toBe(false);
    fireEvent.click(vendorBox);
    expect(installBtn.disabled).toBe(false);

    fireEvent.click(installBtn);
    await waitFor(() => expect(onInstallModules).toHaveBeenCalledTimes(1));

    fireEvent.click(screen.getByTestId("wizard-enter-workbench"));
    await waitFor(() => expect(onAdoptDetectedRestricted).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(onCompleteWizard).toHaveBeenCalledTimes(1));
  });

  it("hides host_usable restricted tools on Step 3, renders unified NesvilabBatchCard for missing Nesvilab tools, and shows 2-way exit for mismatched non-Nesvilab tool", async () => {
    const onAdoptRestricted = vi.fn().mockResolvedValue({
      ok: true,
      tool: "diann",
      path: "/opt/proteomics/diann-old",
      sha256: "def456",
      sha256_matched: false,
      custom_version: true,
      registered_tools: ["diann"],
    });

    render(
      <SetupWizardDialog
        open
        catalog={MANAGED_CATALOG}
        academicProfile={{
          first_name: "Ada",
          last_name: "Lovelace",
          email: "ada@example.org",
          institution: "Example Lab",
        }}
        modelUsable
        tasks={[]}
        onOpenModelSettings={vi.fn()}
        onInstallModules={vi.fn()}
        onAcquireRestricted={vi.fn()}
        onAdoptRestricted={onAdoptRestricted}
        onAdoptDetectedRestricted={vi.fn().mockResolvedValue({ ok: true, adopted: [], skipped: [] })}
        onRequestNesvilabBatchCodes={vi.fn()}
        onScanDirectory={vi.fn()}
        onCompleteWizard={vi.fn().mockResolvedValue(undefined)}
        onClose={vi.fn()}
      />,
    );

    // Step 1 -> Step 2: select bottomup-fragpipe (msfragger host_usable=true, ionquant missing) + dia (diann mismatch).
    fireEvent.click(screen.getByTestId("wizard-step1-next"));
    fireEvent.click(screen.getByTestId("wizard-scenario-topdown-default"));
    fireEvent.click(screen.getByTestId("wizard-scenario-bottomup-fragpipe"));
    fireEvent.click(screen.getByTestId("wizard-scenario-dia"));

    // Untick fragpipe-open via collapsed customize modules toggle down to 0 B.
    fireEvent.click(screen.getByTestId("wizard-toggle-module-override"));
    expect(screen.queryByTestId("wizard-module-toggle-java21")).toBeNull();
    fireEvent.click(screen.getByTestId("wizard-module-toggle-fragpipe-open"));
    expect(screen.getByTestId("wizard-selected-size").textContent).toContain("0 B");

    fireEvent.click(screen.getByTestId("wizard-next"));

    // Step 3: MSFragger is host_usable -> NOT listed in NesvilabBatchCard or missing rows!
    expect(screen.getByTestId("wizard-step-3")).toBeInTheDocument();
    expect(screen.getByTestId("wizard-auto-reused-note")).toHaveTextContent("MSFragger");
    expect(screen.getByTestId("nesvilab-batch-card")).toBeInTheDocument();
    expect(screen.getByTestId("nesvilab-batch-tool-ionquant")).toBeInTheDocument();
    expect(screen.queryByTestId("nesvilab-batch-tool-msfragger")).toBeNull();

    // Non-Nesvilab DIA-NN with host_mismatch_path shows 2-way exit right on Step 3.
    expect(screen.getByTestId("wizard-missing-restricted-diann")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("wizard-use-local-diann"));
    await waitFor(() =>
      expect(onAdoptRestricted).toHaveBeenCalledWith("diann", {
        path: "/opt/proteomics/diann-old",
        allow_unverified_version: true,
      }),
    );
  });

  it("keeps dependent module locked until dependent is unticked and shows all-ready banner when nothing is missing", () => {
    render(
      <SetupWizardDialog
        open
        catalog={MANAGED_CATALOG}
        academicProfile={null}
        modelUsable
        tasks={[]}
        onOpenModelSettings={vi.fn()}
        onInstallModules={vi.fn()}
        onAcquireRestricted={vi.fn()}
        onScanDirectory={vi.fn()}
        onCompleteWizard={vi.fn().mockResolvedValue(undefined)}
        onClose={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByTestId("wizard-step1-next"));
    fireEvent.click(screen.getByTestId("wizard-toggle-module-override"));

    const wineBox = screen.getByTestId("wizard-module-toggle-wine") as HTMLInputElement;
    const rawBox = screen.getByTestId("wizard-module-toggle-raw-converter") as HTMLInputElement;
    expect(wineBox.disabled).toBe(true);
    fireEvent.click(rawBox);
    expect(wineBox.disabled).toBe(false);
    fireEvent.click(wineBox);
    expect(wineBox.checked).toBe(false);
    fireEvent.click(rawBox);
    expect(wineBox.checked).toBe(true);
    expect(wineBox.disabled).toBe(true);

    // Switch to all-ready scenario bottomup-open -> Step 3 renders green all-ready banner.
    fireEvent.click(screen.getByTestId("wizard-scenario-topdown-default"));
    fireEvent.click(screen.getByTestId("wizard-scenario-bottomup-open"));
    fireEvent.click(screen.getByTestId("wizard-next"));

    expect(screen.getByTestId("wizard-all-ready")).toBeInTheDocument();
    expect(screen.queryByTestId("wizard-start-install")).toBeNull();
  });

  it("supports unmanaged mode cleanly across 3 steps with host discovery and local version adopt without 503 install buttons", async () => {
    const onAdoptRestricted = vi.fn().mockResolvedValue({
      ok: true,
      tool: "diann",
      path: "/opt/proteomics/diann-old",
      sha256: "def456",
      sha256_matched: false,
      custom_version: true,
      registered_tools: ["diann"],
    });
    const unmanaged: ToolsCatalog = {
      ...MANAGED_CATALOG,
      managed_install_available: false,
      modules: [],
    };

    render(
      <SetupWizardDialog
        open
        catalog={unmanaged}
        academicProfile={null}
        modelUsable={false}
        tasks={[]}
        onOpenModelSettings={vi.fn()}
        onInstallModules={vi.fn()}
        onAcquireRestricted={vi.fn()}
        onAdoptRestricted={onAdoptRestricted}
        onScanDirectory={vi.fn()}
        onCompleteWizard={vi.fn().mockResolvedValue(undefined)}
        onClose={vi.fn()}
      />,
    );

    expect(screen.getByTestId("wizard-step-1")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("wizard-step1-skip"));

    // Step 2: host discovery bar works, local version adopt works, no 503 install buttons.
    expect(screen.getByTestId("wizard-step-2")).toBeInTheDocument();
    expect(screen.getByTestId("host-discovery-summary")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("host-discovery-toggle"));
    expect(screen.getByTestId("discovery-use-local-diann")).toBeInTheDocument();
    expect(screen.queryByTestId("discovery-get-verified-diann")).toBeNull();

    fireEvent.click(screen.getByTestId("wizard-next"));

    // Step 3: no 503 install buttons or NesvilabBatchCard, local version adopt still available, and NOT falsely all-ready.
    expect(screen.getByTestId("wizard-step-3")).toBeInTheDocument();
    expect(screen.queryByTestId("wizard-start-install")).toBeNull();
    expect(screen.queryByTestId("nesvilab-batch-card")).toBeNull();
    expect(screen.queryByTestId("wizard-all-ready")).toBeNull();
    expect(screen.getByTestId("wizard-use-local-diann")).toBeInTheDocument();
  });

  it("releases batchBusy deadlock if NesvilabBatchCard unmounts mid-download when catalog marks tool installed", async () => {
    const onRequestBatchCodes = vi.fn().mockResolvedValue({
      ok: true,
      email: "ada@example.org",
      results: [{ tool: "ionquant", ok: true, message: "Sent" }],
    });
    const onAcquireRestricted = vi.fn().mockResolvedValue({
      task_id: "t-iq-1",
      kind: "restricted_acquire",
      targets: ["ionquant"],
      status: "running",
      stage: "downloading",
      downloaded_bytes: 0,
      total_bytes: 100,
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
    const waitForTask = vi.fn(() => new Promise<never>(() => {}));
    const onCompleteWizard = vi.fn().mockResolvedValue(undefined);
    const onClose = vi.fn();

    const props = {
      open: true,
      catalog: MANAGED_CATALOG,
      academicProfile: {
        first_name: "Ada",
        last_name: "Lovelace",
        email: "ada@example.org",
        institution: "Example Lab",
      },
      modelUsable: true,
      tasks: [],
      onOpenModelSettings: vi.fn(),
      onInstallModules: vi.fn(),
      onAcquireRestricted,
      onRequestNesvilabBatchCodes: onRequestBatchCodes,
      onScanDirectory: vi.fn(),
      waitForTask,
      onCompleteWizard,
      onClose,
    };

    const view = render(<SetupWizardDialog {...props} />);
    fireEvent.click(screen.getByTestId("wizard-step1-next"));
    fireEvent.click(screen.getByTestId("wizard-scenario-topdown-default"));
    fireEvent.click(screen.getByTestId("wizard-scenario-bottomup-fragpipe"));
    fireEvent.click(screen.getByTestId("wizard-next"));

    for (const box of screen
      .getByTestId("nesvilab-batch-agreements")
      .querySelectorAll<HTMLInputElement>('input[type="checkbox"]')) {
      fireEvent.click(box);
    }
    fireEvent.click(screen.getByTestId("nesvilab-batch-request-codes"));
    fireEvent.change(await screen.findByTestId("nesvilab-batch-code-ionquant"), { target: { value: "CODE-1" } });
    fireEvent.click(screen.getByTestId("nesvilab-batch-download-all"));

    await waitFor(() => expect(waitForTask).toHaveBeenCalledTimes(1));
    expect((screen.getByTestId("wizard-enter-workbench") as HTMLButtonElement).disabled).toBe(true);

    // Catalog updates to mark ionquant installed while waitForTask is still pending -> NesvilabBatchCard unmounts.
    const updatedCatalog: ToolsCatalog = {
      ...MANAGED_CATALOG,
      restricted: MANAGED_CATALOG.restricted.map((r) =>
        r.name === "ionquant" ? { ...r, installed: true, host_usable: true, linked: false } : r,
      ),
    };
    view.rerender(<SetupWizardDialog {...props} catalog={updatedCatalog} />);

    await waitFor(() => expect(screen.queryByTestId("nesvilab-batch-card")).toBeNull());
    const enterBtn = screen.getByTestId("wizard-enter-workbench") as HTMLButtonElement;
    expect(enterBtn.disabled).toBe(false);

    // Managed non-linked download must NOT be mislabeled as host auto-reused.
    expect(screen.getByTestId("wizard-auto-reused-note")).not.toHaveTextContent("IonQuant");

    fireEvent.click(enterBtn);
    await waitFor(() => expect(onCompleteWizard).toHaveBeenCalledTimes(1));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("handles setup-state save failure gracefully without trapping the user", async () => {
    const onCompleteWizard = vi.fn().mockRejectedValue(new Error("Forbidden"));
    const onClose = vi.fn();
    render(
      <SetupWizardDialog
        open
        catalog={{ ...MANAGED_CATALOG, modules: [] }}
        academicProfile={null}
        modelUsable
        tasks={[]}
        onOpenModelSettings={vi.fn()}
        onInstallModules={vi.fn()}
        onAcquireRestricted={vi.fn()}
        onScanDirectory={vi.fn()}
        onCompleteWizard={onCompleteWizard}
        onClose={onClose}
      />,
    );

    fireEvent.click(screen.getByTestId("wizard-step1-next"));
    fireEvent.click(screen.getByTestId("wizard-next"));
    fireEvent.click(screen.getByTestId("wizard-enter-workbench"));

    const errEl = await screen.findByTestId("wizard-install-error");
    expect(errEl).toHaveTextContent("Forbidden");
    expect(onClose).not.toHaveBeenCalled();
  });
});
