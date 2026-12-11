import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LangProvider } from "@/i18n";
import type { ProgramMetadata } from "@/lib/sweep-types";
import { resetToolRegistry, type RegistryTool } from "@/lib/tool-registry/registry";
import { StartSweepForm } from "./start-sweep-form";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

const PROGRAMS: ProgramMetadata[] = [
  {
    name: "param_tuning",
    title: "Parameter Tuning",
    description: "Coordinate and model-assisted parameter optimization.",
    supported_objectives: ["balanced", "depth", "annotation"],
    supported_actions: ["tune_params"],
    metric_dimensions: ["proteoform_pass_count", "named_ptm_count"],
    phase_names: [],
    phases: [],
  },
  {
    name: "ptm_discovery",
    title: "PTM Discovery & Localization",
    description: "Evidence-driven PTM matching and localization.",
    supported_objectives: ["annotation", "balanced", "depth"],
    supported_actions: ["generate_mod_table", "tune_params"],
    metric_dimensions: ["localized_ptm_count", "named_ptm_count"],
    phase_names: [],
    phases: [],
  },
  {
    name: "truncation_profiling",
    title: "Truncation & Cleavage Profiling",
    description: "Proteoform boundary classification and cleavage motif enrichment.",
    supported_objectives: ["annotation", "balanced"],
    supported_actions: ["run_analysis", "tune_params"],
    metric_dimensions: ["truncated_proteoform_count", "cleavage_site_count"],
    phase_names: [],
    phases: [],
  },
  {
    name: "sav_mutation",
    title: "SAV Mutation Verification & Disambiguation",
    description: "Variant FASTA generation and PTM vs SAV disambiguation.",
    supported_objectives: ["sav_disambiguation", "balanced"],
    supported_actions: ["build_variant_fasta", "tune_params"],
    metric_dimensions: ["confirmed_sav_count", "disambiguated_sav_count"],
    phase_names: [],
    phases: [],
  },
  {
    name: "deep_characterization",
    title: "Deep Proteoform Characterization",
    description: "Four-phase composable characterization pipeline.",
    supported_objectives: ["balanced", "annotation", "sav_disambiguation"],
    supported_actions: ["tune_params", "generate_mod_table", "run_analysis", "build_variant_fasta"],
    metric_dimensions: ["proteoform_pass_count", "localized_ptm_count", "confirmed_sav_count"],
    phase_names: ["baseline_tuning", "ptm_discovery", "truncation_profiling", "sav_mutation"],
    phases: [],
  },
  {
    name: "custom_new_program",
    title: "Custom Dynamic Program",
    description: "Backend-registered custom program for zero-code UI discovery.",
    supported_objectives: ["custom_novel_objective", "balanced"],
    supported_actions: ["build_variant_fasta", "tune_params"],
    metric_dimensions: ["custom_score_dim"],
    phase_names: ["phase_alpha", "phase_beta"],
    phases: [],
  },
];

type PostCall = { url: string; body: Record<string, unknown> };
let postCalls: PostCall[] = [];

function mockProgramsApi(programs: ProgramMetadata[] | Error) {
  postCalls = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/autosearch/programs") {
        if (programs instanceof Error) {
          return new Response(programs.message, { status: 500 });
        }
        return Response.json({ programs });
      }
      if (url === "/api/autosearch" && init?.method === "POST") {
        const body = JSON.parse(String(init.body)) as Record<string, unknown>;
        postCalls.push({ url, body });
        return Response.json({ run_id: "as-v2-test", pid: 123, outputs_dir: "/tmp/as-v2-test" });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    }),
  );
}

beforeEach(() => {
  localStorage.setItem("td.lang", "en");
});

afterEach(() => {
  cleanup();
  resetToolRegistry();
  localStorage.clear();
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

describe("StartSweepForm metadata-driven program discovery", () => {
  it("renders backend programs dynamically, toggles variant table by capability, allows empty goal, and submits StartSweepBody", async () => {
    mockProgramsApi(PROGRAMS);
    const onStarted = vi.fn();
    render(
      <LangProvider>
        <StartSweepForm onClose={() => {}} onStarted={onStarted} threadId="thread-42" />
      </LangProvider>,
    );

    const programSelect = await screen.findByTestId("program-select");
    const options = within(programSelect).getAllByRole("option");
    expect(options.map((o) => o.textContent)).toContain("Custom Dynamic Program");
    expect(options).toHaveLength(PROGRAMS.length);

    // Selecting param_tuning hides variant_table_path because build_variant_fasta is absent.
    fireEvent.change(programSelect, { target: { value: "param_tuning" } });
    expect(screen.queryByTestId("variant-table-field")).not.toBeInTheDocument();

    // Selecting the custom backend program reveals its description, phases, custom objective, and variant table input.
    fireEvent.change(programSelect, { target: { value: "custom_new_program" } });
    expect(screen.getByText("Backend-registered custom program for zero-code UI discovery.")).toBeInTheDocument();
    expect(screen.getByText("phase_alpha")).toBeInTheDocument();
    expect(screen.getByText("phase_beta")).toBeInTheDocument();

    const objectiveSelect = screen.getByTestId("objective-select");
    const objOptions = within(objectiveSelect).getAllByRole("option");
    expect(objOptions.map((o) => (o as HTMLOptionElement).value)).toEqual([
      "custom_novel_objective",
      "balanced",
    ]);

    const variantField = screen.getByTestId("variant-table-field");
    expect(variantField).toBeInTheDocument();

    // Fill spectra + FASTA + optional variant table; leave goalValue empty to verify v2 does not block.
    fireEvent.change(screen.getByLabelText("Dataset (.msalign)"), {
      target: { value: "/data/sample.msalign" },
    });
    fireEvent.change(screen.getByLabelText("FASTA"), {
      target: { value: "/data/proteome.fasta" },
    });
    fireEvent.change(within(variantField).getByPlaceholderText("/absolute/path…"), {
      target: { value: "/data/variants.vcf" },
    });

    fireEvent.click(screen.getByRole("button", { name: "Start AutoSearch" }));

    await waitFor(() => expect(postCalls).toHaveLength(1));
    expect(postCalls[0].body).toMatchObject({
      program: "custom_new_program",
      harness: "v2",
      objective: "custom_novel_objective",
      dataset_path: "/data/sample.msalign",
      fasta_path: "/data/proteome.fasta",
      variant_table_path: "/data/variants.vcf",
      goal_value: null,
      thread_id: "thread-42",
    });
    expect(onStarted).toHaveBeenCalledWith("as-v2-test");
  });

  it("falls back cleanly to legacy form behavior when /programs returns empty or fails", async () => {
    mockProgramsApi([]);
    const onStarted = vi.fn();
    render(
      <LangProvider>
        <StartSweepForm onClose={() => {}} onStarted={onStarted} threadId="thread-1" />
      </LangProvider>,
    );

    await waitFor(() => expect(screen.queryByTestId("program-select")).not.toBeInTheDocument());

    fireEvent.change(screen.getByLabelText("Dataset (.msalign)"), {
      target: { value: "/data/legacy.msalign" },
    });
    fireEvent.change(screen.getByLabelText("FASTA"), {
      target: { value: "/data/proteome.fasta" },
    });
    fireEvent.change(screen.getByTestId("goal-value-input"), { target: { value: "42" } });

    fireEvent.click(screen.getByRole("button", { name: "Start AutoSearch" }));

    await waitFor(() => expect(postCalls).toHaveLength(1));
    expect(postCalls[0].body.goal_value).toBe(42);
    expect(postCalls[0].body.program).toBeUndefined();
    expect(onStarted).toHaveBeenCalledWith("as-v2-test");
  });
});

const BUILTIN_TOPDOWN_TOOLS: RegistryTool[] = [
  {
    name: "toppic",
    label: "TopPIC",
    summary: "",
    family: ["top-down", "search-engine"],
    version: "1.8.1",
    origin: "builtin",
    available: true,
    unavailable_reason: null,
    multi_parent: "single",
    inputs: [],
    outputs: [],
    declared_inputs: [{ role: "spectra", type: "msalign.ms2" }],
    declared_outputs: [{ pattern: "*_proteoform.tsv", type: "proteoform_tsv" }],
  },
  {
    name: "topfd",
    label: "TopFD",
    summary: "",
    family: ["top-down", "deconvolution"],
    version: "1.8.1",
    origin: "builtin",
    available: true,
    unavailable_reason: null,
    multi_parent: "single",
    inputs: [],
    outputs: [],
    declared_inputs: [{ role: "spectra", type: "mzml" }],
    declared_outputs: [
      { pattern: "*.msalign", type: "msalign.ms2" },
      { pattern: "*.feature", type: "feature.ms2" },
    ],
  },
];

function mockSweepFormApis(toolsResult: RegistryTool[] | number) {
  postCalls = [];
  const toolRequests: string[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes("/api/tools")) {
        toolRequests.push(url);
        if (typeof toolsResult === "number") {
          return new Response("unavailable", { status: toolsResult });
        }
        return Response.json({ rev: "r-form", tools: toolsResult, invalid: [] });
      }
      if (url === "/api/autosearch/programs") {
        return Response.json({ programs: [] });
      }
      if (url === "/api/autosearch" && init?.method === "POST") {
        const body = JSON.parse(String(init.body)) as Record<string, unknown>;
        postCalls.push({ url, body });
        return Response.json({ run_id: "as-mode-test", pid: 456, outputs_dir: "/tmp/as-mode-test" });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    }),
  );
  return { toolRequests };
}

describe("StartSweepForm mode resolution and fail-closed guard", () => {
  it("loads /api/tools via useToolRegistry and submits toppic, topfd, and joint modes", async () => {
    const { toolRequests } = mockSweepFormApis(BUILTIN_TOPDOWN_TOOLS);
    const onStarted = vi.fn();
    render(
      <LangProvider>
        <StartSweepForm onClose={() => {}} onStarted={onStarted} threadId="thread-7" />
      </LangProvider>,
    );

    const searchBtn = await screen.findByRole("button", { name: "TopPIC only" });
    const deconvBtn = screen.getByRole("button", { name: "TopFD only" });
    const jointBtn = screen.getByRole("button", { name: "Joint TopFD + TopPIC" });
    expect(toolRequests.some((u) => u.includes("thread_id=thread-7"))).toBe(true);

    // Search mode -> toppic
    fireEvent.click(searchBtn);
    fireEvent.change(screen.getByLabelText("Dataset (.msalign)"), { target: { value: "/data/a.msalign" } });
    fireEvent.change(screen.getByLabelText("FASTA"), { target: { value: "/data/db.fasta" } });
    fireEvent.change(screen.getByTestId("goal-value-input"), { target: { value: "50" } });
    fireEvent.click(screen.getByRole("button", { name: "Start AutoSearch" }));
    await waitFor(() => expect(postCalls).toHaveLength(1));
    expect(postCalls[0].body.mode).toBe("toppic");

    // Deconv mode -> topfd
    fireEvent.click(deconvBtn);
    fireEvent.change(screen.getByLabelText("Raw mzML"), { target: { value: "/data/a.mzML" } });
    fireEvent.click(screen.getByRole("button", { name: "Start AutoSearch" }));
    await waitFor(() => expect(postCalls).toHaveLength(2));
    expect(postCalls[1].body.mode).toBe("topfd");

    // Joint mode -> joint
    fireEvent.click(jointBtn);
    fireEvent.click(screen.getByRole("button", { name: "Start AutoSearch" }));
    await waitFor(() => expect(postCalls).toHaveLength(3));
    expect(postCalls[2].body.mode).toBe("joint");
  });

  it("fails closed in deconv mode when /api/tools is unavailable instead of submitting mode=null", async () => {
    mockSweepFormApis(503);
    const onStarted = vi.fn();
    render(
      <LangProvider>
        <StartSweepForm onClose={() => {}} onStarted={onStarted} threadId="thread-fail" />
      </LangProvider>,
    );

    const deconvBtn = await screen.findByRole("button", { name: "deconvolution tool only" });
    fireEvent.click(deconvBtn);
    fireEvent.change(screen.getByLabelText("Raw mzML"), { target: { value: "/data/a.mzML" } });
    fireEvent.change(screen.getByLabelText("FASTA"), { target: { value: "/data/db.fasta" } });
    fireEvent.change(screen.getByTestId("goal-value-input"), { target: { value: "50" } });

    const submitBtn = screen.getByRole("button", { name: "Start AutoSearch" });
    expect(submitBtn).toBeDisabled();
    fireEvent.submit(submitBtn.closest("form")!);

    await new Promise((r) => setTimeout(r, 30));
    expect(postCalls).toHaveLength(0);
    expect(onStarted).not.toHaveBeenCalled();
  });
});
