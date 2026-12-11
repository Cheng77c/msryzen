import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { LangProvider } from "@/i18n";
import { getEvidence, getWorldState, listPrograms } from "@/lib/sweep-api";
import type {
  EvidenceRecord,
  HarnessArchive,
  ProgramMetadata,
  SweepRun,
  SweepStatus,
  WorldStateSnapshot,
} from "@/lib/sweep-types";
import { SweepCard } from "../sweep-card";
import { ElitesSummaryCard } from "./ElitesSummaryCard";
import { EvidenceLedgerPanel } from "./EvidenceLedgerPanel";
import { HarnessPhaseStepper } from "./HarnessPhaseStepper";
import { RunDetail } from "./run-detail";
import { toRunView } from "./run-view";
import { inputs, jointStatus } from "./fixtures.test";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

const DEEP_METADATA: ProgramMetadata = {
  name: "deep_characterization",
  title: "Deep Proteoform Characterization",
  description: "Four-phase composable search program.",
  supported_objectives: ["balanced", "annotation", "sav_disambiguation"],
  supported_actions: ["tune_params", "generate_mod_table", "run_analysis", "build_variant_fasta"],
  metric_dimensions: ["proteoform_pass_count", "localized_ptm_count", "confirmed_sav_count"],
  phase_names: ["baseline_tuning", "ptm_discovery", "truncation_profiling", "sav_mutation"],
  phases: [
    {
      phase_id: "baseline_tuning",
      program_name: "param_tuning",
      budget_weight: 0.35,
      required_capabilities: [],
      objective: "balanced",
      description: "Baseline parameter tuning",
    },
    {
      phase_id: "ptm_discovery",
      program_name: "ptm_discovery",
      budget_weight: 0.25,
      required_capabilities: [],
      objective: "annotation",
      description: "PTM discovery",
    },
    {
      phase_id: "truncation_profiling",
      program_name: "truncation_profiling",
      budget_weight: 0.2,
      required_capabilities: [],
      objective: "balanced",
      description: "Truncation profiling",
    },
    {
      phase_id: "sav_mutation",
      program_name: "sav_mutation",
      budget_weight: 0.2,
      required_capabilities: [],
      objective: "sav_disambiguation",
      description: "SAV verification",
    },
  ],
};

const SAMPLE_EVIDENCE: EvidenceRecord[] = [
  {
    evidence_id: "ev-1",
    kind: "ptm_shift_cluster",
    source_trial_id: "trial-001",
    payload: { delta_mass: 42.0106, support: 14, candidate: "Acetyl" },
    confidence: 0.92,
    artifact_rel: "trials/trial-001/shifts.json",
  },
  {
    evidence_id: "ev-2",
    kind: "cleavage_motif",
    source_trial_id: "trial-002",
    payload: { motif: "D|G", enrichment: 3.4 },
    confidence: 0.81,
    artifact_rel: "trials/trial-002/cleavage.json",
  },
  {
    evidence_id: "ev-3",
    kind: "sav_disambiguation",
    source_trial_id: "trial-003",
    payload: { substitution: "N12D", delta_log10_evalue: 4.5, confirmed: true },
    confidence: 0.95,
    artifact_rel: "trials/trial-003/sav.json",
  },
  {
    evidence_id: "ev-4",
    kind: "novel_custom_evidence",
    source_trial_id: "trial-004",
    payload: { novel_tag: "alpha-7", count: 5 },
    confidence: 0.76,
    artifact_rel: "trials/trial-004/custom.json",
  },
];

beforeEach(() => {
  localStorage.setItem("td.lang", "en");
  globalThis.ResizeObserver ??= class {
    observe() {}
    unobserve() {}
    disconnect() {}
  } as unknown as typeof ResizeObserver;
  Element.prototype.scrollIntoView ??= () => {};
});

afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("Search Harness v2 API client resilience", () => {
  it("returns null on 404 for world-state and evidence, and normalizes backend evidence payloads", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/autosearch/programs") {
          return Response.json({ programs: [DEEP_METADATA] });
        }
        if (url === "/api/autosearch/run-missing/world-state") {
          return new Response(JSON.stringify({ detail: "WorldState not found" }), { status: 404 });
        }
        if (url === "/api/autosearch/run-missing/evidence") {
          return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
        }
        if (url === "/api/autosearch/run-live/evidence") {
          return Response.json({
            run_id: "run-live",
            program_name: "deep_characterization",
            kind_filter: null,
            count: 2,
            total_count: 2,
            by_kind: { ptm_shift_cluster: 1, novel_custom_evidence: 1 },
            evidence: [SAMPLE_EVIDENCE[0], SAMPLE_EVIDENCE[3]],
          });
        }
        throw new Error(`Unexpected URL: ${url}`);
      }),
    );

    const programs = await listPrograms();
    expect(programs).toHaveLength(1);
    expect(programs[0].name).toBe("deep_characterization");

    expect(await getWorldState("run-missing")).toBeNull();
    expect(await getEvidence("run-missing")).toBeNull();

    const ev = await getEvidence("run-live");
    expect(ev).not.toBeNull();
    expect(ev?.total).toBe(2);
    expect(ev?.counts_by_kind).toEqual({ ptm_shift_cluster: 1, novel_custom_evidence: 1 });
    expect(ev?.records).toHaveLength(2);
    expect(ev?.records[1].kind).toBe("novel_custom_evidence");
  });
});

describe("Decoupled v2 UI components", () => {
  it("renders arbitrary EvidenceRecord kinds automatically and shows empty state when empty", () => {
    const { rerender } = render(
      <LangProvider>
        <EvidenceLedgerPanel records={SAMPLE_EVIDENCE} />
      </LangProvider>,
    );

    const groups = screen.getAllByTestId("evidence-group");
    expect(groups.map((g) => g.getAttribute("data-kind"))).toEqual([
      "ptm_shift_cluster",
      "cleavage_motif",
      "sav_disambiguation",
      "novel_custom_evidence",
    ]);
    expect(screen.getByText("Source trial: trial-004")).toBeInTheDocument();
    expect(screen.getByText("alpha-7", { exact: false })).toBeInTheDocument();
    expect(screen.getByText("Artifact: trials/trial-004/custom.json")).toBeInTheDocument();
    expect(screen.getByText(/76%/)).toBeInTheDocument();

    rerender(
      <LangProvider>
        <EvidenceLedgerPanel records={[]} />
      </LangProvider>,
    );
    expect(screen.getByTestId("evidence-ledger-empty")).toBeInTheDocument();
  });

  it("renders a 4-phase HarnessPhaseStepper from backend metadata with completed, current, and pending states", () => {
    render(
      <LangProvider>
        <HarnessPhaseStepper
          phaseNames={DEEP_METADATA.phase_names}
          phases={DEEP_METADATA.phases}
          completedPhases={["baseline_tuning", "ptm_discovery"]}
          currentPhase="truncation_profiling"
          phaseCyclesUsed={{ baseline_tuning: 3, ptm_discovery: 2, truncation_profiling: 1 }}
        />
      </LangProvider>,
    );

    const stepper = screen.getByTestId("harness-phase-stepper");
    const items = within(stepper).getAllByRole("listitem");
    expect(items.map((el) => el.getAttribute("data-phase"))).toEqual([
      "baseline_tuning",
      "ptm_discovery",
      "truncation_profiling",
      "sav_mutation",
    ]);
    expect(items.map((el) => el.getAttribute("data-step"))).toEqual([
      "done",
      "done",
      "current",
      "todo",
    ]);
    expect(items[2]).toHaveAttribute("aria-current", "step");
  });

  it("renders multi-dimensional ElitesSummaryCard from archive and metadata without hardcoded metrics", () => {
    const archive: HarnessArchive = {
      elites: {
        confirmed_sav_count: "trial-sav-2",
        disambiguated_sav_count: "trial-sav-2",
        custom_novel_dim: "trial-custom-9",
      },
      scores: {
        confirmed_sav_count: 12,
        disambiguated_sav_count: 9,
        custom_novel_dim: 4.25,
      },
    };
    render(
      <LangProvider>
        <ElitesSummaryCard
          archive={archive}
          metricDimensions={["confirmed_sav_count", "disambiguated_sav_count"]}
          incumbentId="trial-sav-2"
        />
      </LangProvider>,
    );

    const card = screen.getByTestId("elites-summary-card");
    const dims = within(card).getAllByTestId("elite-dimension-row");
    expect(dims.map((d) => d.getAttribute("data-dimension"))).toEqual([
      "confirmed_sav_count",
      "disambiguated_sav_count",
      "custom_novel_dim",
    ]);
    expect(card).toHaveTextContent("trial-sav-2");
    expect(card).toHaveTextContent("trial-custom-9");
    expect(card).toHaveTextContent("4.25");
  });

  it("renders SweepCard with program title, current phase, and evidence count badges", () => {
    const v2Run: SweepRun = {
      run_id: "as-deep-01",
      state: "RUNNING",
      created_at: "2026-12-01T00:00:00Z",
      started_at: "2026-12-01T00:01:00Z",
      finished_at: null,
      harness: "v2",
      program_name: "deep_characterization",
      program_metadata: DEEP_METADATA,
      phase: "ptm_discovery",
      evidence_count: 7,
      cycles: 3,
    };
    render(
      <LangProvider>
        <SweepCard run={v2Run} onClick={() => {}} />
      </LangProvider>,
    );

    expect(screen.getByTestId("card-program-title")).toHaveTextContent("Deep Proteoform Characterization");
    expect(screen.getByTestId("card-phase")).toHaveTextContent("ptm_discovery");
    expect(screen.getByTestId("card-evidence-count")).toHaveTextContent("7");
  });

  it("renders RunDetail cleanly when a brand-new v2 run returns 404 on /world-state and empty evidence", async () => {
    const v2Status: SweepStatus = jointStatus({
      run_id: "as-new-v2",
      state: "RUNNING",
      harness: "v2",
      program_name: "deep_characterization",
      program_metadata: DEEP_METADATA,
      phase: "baseline_tuning",
      completed_phases: [],
      evidence_count: 0,
      objective: "sav_disambiguation",
      cycle_progress: null,
      baseline_pfm: null,
      best_proteoform_pass_count: null,
    });

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/autosearch/as-new-v2") return Response.json(v2Status);
        if (url === "/api/autosearch/as-new-v2/world-state") {
          return new Response(JSON.stringify({ detail: "WorldState not found" }), { status: 404 });
        }
        if (url === "/api/autosearch/as-new-v2/evidence") {
          return Response.json({
            run_id: "as-new-v2",
            program_name: "deep_characterization",
            kind_filter: null,
            count: 0,
            total_count: 0,
            by_kind: {},
            evidence: [],
          });
        }
        if (url.includes("/log?")) return Response.json({ text: "" });
        if (url.endsWith("/cycles")) return Response.json({ cycles: [] });
        if (url.endsWith("/trials")) return Response.json({ trials: [], effects: [], evidence: {} });
        if (url.endsWith("/hypotheses")) return Response.json({ hypotheses: [] });
        if (url.endsWith("/scratch")) return Response.json({ entries: [] });
        if (url.endsWith("/steering")) return Response.json({ directives: [] });
        if (url.endsWith("/results") || url.endsWith("/candidate-modifications")) return Response.json(null);
        throw new Error(`Unexpected request: ${url}`);
      }),
    );

    render(
      <NuqsTestingAdapter searchParams="?threadId=t1">
        <LangProvider>
          <RunDetail runId="as-new-v2" onBack={() => {}} onClose={() => {}} />
        </LangProvider>
      </NuqsTestingAdapter>,
    );

    expect(await screen.findByTestId("run-program-title")).toHaveTextContent("Deep Proteoform Characterization");
    expect(screen.getByTestId("run-objective")).toHaveTextContent("SAV disambiguation");
    await waitFor(() => expect(screen.getByTestId("harness-awaiting-checkpoint")).toBeInTheDocument());
    expect(screen.getByTestId("harness-phase-stepper")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("findings-button"));
    expect(await screen.findByTestId("evidence-ledger-empty")).toBeInTheDocument();
  });

  it("uses server WorldState.incumbent_id and TrialNode.verdict as sole truth for v2 runs", () => {
    const worldState: WorldStateSnapshot = {
      run_id: "as-v2-truth",
      program_name: "sav_mutation",
      harness: "v2",
      baseline_id: "t0",
      incumbent_id: "t2",
      phase: "sav_mutation",
      completed_phases: [],
      archive: {
        elites: { confirmed_sav_count: "t2" },
        scores: { confirmed_sav_count: 8 },
      },
      trials: [
        {
          trial_id: "t0",
          parent_id: null,
          phase: "sav_mutation",
          cycle: 0,
          split: "selection",
          action: { kind: "tune_params" },
          config: { search: {} },
          metrics: { proteoform_pass_count: 100, confirmed_sav_count: 2 },
          artifacts: {},
          verdict: null,
          status: "ok",
        },
        {
          trial_id: "t1",
          parent_id: "t0",
          phase: "sav_mutation",
          cycle: 1,
          split: "selection",
          action: { kind: "tune_params" },
          config: { search: { mode: "a" } },
          // Higher proteoform count, but server explicitly rejected it.
          metrics: { proteoform_pass_count: 120, confirmed_sav_count: 2 },
          artifacts: {},
          verdict: { kind: "rejected", reason: "no sav gain" },
          status: "ok",
        },
        {
          trial_id: "t2",
          parent_id: "t0",
          phase: "sav_mutation",
          cycle: 2,
          split: "selection",
          action: { kind: "build_variant_fasta" },
          config: { search: { mode: "b" } },
          // Lower proteoform count, yet server explicitly adopted it as incumbent.
          metrics: { proteoform_pass_count: 95, confirmed_sav_count: 8 },
          artifacts: {},
          verdict: { kind: "adopted", adopted_by: "sav_disambiguation", reason: "sav verified" },
          status: "ok",
        },
      ],
      evidence: [],
    };

    const view = toRunView(
      inputs({
        status: jointStatus({
          run_id: "as-v2-truth",
          harness: "v2",
          program_name: "sav_mutation",
          objective: "sav_disambiguation",
          incumbent_id: "t2",
          baseline_id: "t0",
        }),
        worldState,
      }),
    );

    const byId = Object.fromEntries(view.trials.map((t) => [t.trialId, t]));
    expect(byId.t1.becameIncumbent).toBe(false);
    expect(byId.t1.isIncumbent).toBe(false);
    expect(byId.t2.becameIncumbent).toBe(true);
    expect(byId.t2.isIncumbent).toBe(true);
    expect(byId.t2.verdict).toBe("resolved_gain");
    expect(byId.t1.verdict).toBe("noise");
  });

  it("isolates run state when switching from a v2 run to a v1 run with delayed out-of-order responses", async () => {
    const delayed: {
      worldState: ((r: Response) => void) | null;
      evidence: ((r: Response) => void) | null;
    } = { worldState: null, evidence: null };
    let worldStateCalls = 0;

    const v2Status = jointStatus({
      run_id: "run-v2",
      state: "COMPLETED",
      harness: "v2",
      program_name: "deep_characterization",
      program_metadata: DEEP_METADATA,
      phase: "sav_mutation",
      completed_phases: ["baseline_tuning", "ptm_discovery", "truncation_profiling"],
      evidence_count: 1,
      cycle_progress: null,
    });
    const v2WorldState: WorldStateSnapshot = {
      run_id: "run-v2",
      program_name: "deep_characterization",
      harness: "v2",
      program_metadata: DEEP_METADATA,
      baseline_id: "v2-t0",
      incumbent_id: "v2-t1",
      phase: "sav_mutation",
      completed_phases: ["baseline_tuning"],
      archive: { elites: { confirmed_sav_count: "v2-t1" }, scores: { confirmed_sav_count: 5 } },
      trials: [
        {
          trial_id: "v2-t0",
          parent_id: null,
          phase: "baseline_tuning",
          cycle: 0,
          split: "selection",
          action: { kind: "tune_params" },
          config: {},
          metrics: { proteoform_pass_count: 10 },
          artifacts: {},
          verdict: null,
          status: "ok",
        },
        {
          trial_id: "v2-t1",
          parent_id: "v2-t0",
          phase: "sav_mutation",
          cycle: 1,
          split: "selection",
          action: { kind: "build_variant_fasta" },
          config: {},
          metrics: { proteoform_pass_count: 12, confirmed_sav_count: 5 },
          artifacts: {},
          verdict: { kind: "adopted", reason: "v2 win" },
          status: "ok",
        },
      ],
      evidence: [SAMPLE_EVIDENCE[3]],
    };
    const v1Status = jointStatus({
      run_id: "run-v1",
      state: "COMPLETED",
      harness: undefined,
      program_name: undefined,
      program_metadata: undefined,
      phase: undefined,
      evidence_count: undefined,
      cycle_progress: null,
    });

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/autosearch/run-v2") return Response.json(v2Status);
        if (url === "/api/autosearch/run-v2/world-state") {
          worldStateCalls += 1;
          if (worldStateCalls === 1) return Response.json(v2WorldState);
          return new Promise<Response>((res) => {
            delayed.worldState = res;
          });
        }
        if (url === "/api/autosearch/run-v2/evidence") {
          if (worldStateCalls === 1) {
            return Response.json({
              run_id: "run-v2",
              total_count: 1,
              by_kind: { novel_custom_evidence: 1 },
              evidence: [SAMPLE_EVIDENCE[3]],
            });
          }
          return new Promise<Response>((res) => {
            delayed.evidence = res;
          });
        }
        if (url === "/api/autosearch/run-v1") return Response.json(v1Status);
        if (url.endsWith("/cycles")) return Response.json({ cycles: [] });
        if (url.endsWith("/trials")) return Response.json({ trials: [], effects: [], evidence: {}, selection_split: "A" });
        if (url.endsWith("/hypotheses")) return Response.json({ hypotheses: [] });
        if (url.endsWith("/scratch")) return Response.json({ entries: [] });
        if (url.endsWith("/steering")) return Response.json({ directives: [] });
        if (url.endsWith("/results") || url.endsWith("/candidate-modifications")) return Response.json(null);
        throw new Error(`Unexpected request: ${url}`);
      }),
    );

    const { rerender } = render(
      <NuqsTestingAdapter searchParams="?threadId=t1">
        <LangProvider>
          <RunDetail runId="run-v2" onBack={() => {}} onClose={() => {}} />
        </LangProvider>
      </NuqsTestingAdapter>,
    );

    expect(await screen.findByTestId("run-program-title")).toHaveTextContent("Deep Proteoform Characterization");
    expect(await screen.findByTestId("harness-phase-stepper")).toBeInTheDocument();
    expect(await screen.findByTestId("elites-summary-card")).toBeInTheDocument();

    // Switch to a v1 run in the same mounted RunDetail component.
    rerender(
      <NuqsTestingAdapter searchParams="?threadId=t1">
        <LangProvider>
          <RunDetail runId="run-v1" onBack={() => {}} onClose={() => {}} />
        </LangProvider>
      </NuqsTestingAdapter>,
    );

    await waitFor(() => {
      expect(screen.queryByTestId("run-program-title")).not.toBeInTheDocument();
      expect(screen.queryByTestId("harness-phase-stepper")).not.toBeInTheDocument();
      expect(screen.queryByTestId("elites-summary-card")).not.toBeInTheDocument();
    });

    // Even if delayed run-v2 responses arrive later, they must never leak into run-v1.
    delayed.worldState?.(Response.json(v2WorldState));
    delayed.evidence?.(
      Response.json({
        run_id: "run-v2",
        total_count: 1,
        by_kind: { novel_custom_evidence: 1 },
        evidence: [SAMPLE_EVIDENCE[3]],
      }),
    );

    fireEvent.click(screen.getByTestId("findings-button"));
    await waitFor(() => {
      expect(screen.queryByTestId("evidence-ledger")).not.toBeInTheDocument();
      expect(screen.queryByText("novel_custom_evidence")).not.toBeInTheDocument();
    });
  });

  it("handles Object.prototype collision kinds, malformed evidence payloads, and non-finite confidence safely", async () => {
    const prototypeKindRecords: EvidenceRecord[] = [
      {
        evidence_id: "ev-proto-1",
        kind: "toString",
        source_trial_id: "t-p1",
        payload: null as unknown as Record<string, unknown>,
        confidence: Number.NaN,
        artifact_rel: "trials/t-p1/out.json",
      },
      {
        evidence_id: "ev-proto-2",
        kind: "constructor",
        source_trial_id: "t-p2",
        payload: { score: 1 },
        confidence: Number.POSITIVE_INFINITY,
        artifact_rel: "trials/t-p2/out.json",
      },
      {
        evidence_id: "ev-proto-3",
        kind: "__proto__",
        source_trial_id: "t-p3",
        payload: { ok: true },
        confidence: 0.5,
        artifact_rel: "trials/t-p3/out.json",
      },
    ];

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/autosearch/run-proto/evidence") {
          return Response.json({ run_id: "run-proto", evidence: prototypeKindRecords });
        }
        if (url === "/api/autosearch/run-null/evidence") {
          return Response.json(null);
        }
        throw new Error(`Unexpected URL: ${url}`);
      }),
    );

    const protoRes = await getEvidence("run-proto");
    expect(protoRes).not.toBeNull();
    expect(protoRes?.counts_by_kind["toString"]).toBe(1);
    expect(protoRes?.counts_by_kind["constructor"]).toBe(1);
    expect(Object.prototype.hasOwnProperty.call(protoRes?.counts_by_kind ?? {}, "__proto__")).toBe(true);
    expect(protoRes?.counts_by_kind["__proto__"]).toBe(1);
    expect(({} as Record<string, unknown>).polluted).toBeUndefined();

    const nullRes = await getEvidence("run-null");
    expect(nullRes).toEqual({
      run_id: "run-null",
      program_name: null,
      kind_filter: null,
      total: 0,
      counts_by_kind: {},
      records: [],
    });

    render(
      <LangProvider>
        <EvidenceLedgerPanel
          records={prototypeKindRecords}
          countsByKind={{}}
        />
      </LangProvider>,
    );
    const groups = screen.getAllByTestId("evidence-group");
    expect(groups.map((g) => g.getAttribute("data-kind"))).toEqual([
      "toString",
      "constructor",
      "__proto__",
    ]);
    expect(screen.queryByText(/NaN%/)).not.toBeInTheDocument();
  });

  it("projects v2 trials from TrialsView without falling back to v1 objective rules while worldState is null", () => {
    const v2Nodes = [
      {
        trial_id: "t0",
        parent_id: null,
        phase: "sav_mutation",
        cycle: 0,
        split: "selection",
        action: { kind: "tune_params" },
        config: { search: {} },
        metrics: { proteoform_pass_count: 100, confirmed_sav_count: 1 },
        artifacts: {},
        verdict: null,
        status: "ok",
      },
      {
        trial_id: "t1",
        parent_id: "t0",
        phase: "sav_mutation",
        cycle: 1,
        split: "selection",
        action: { kind: "tune_params" },
        config: { search: { k: 1 } },
        metrics: { proteoform_pass_count: 130, confirmed_sav_count: 1 },
        artifacts: {},
        verdict: { kind: "rejected", reason: "rejected by server" },
        status: "ok",
      },
      {
        trial_id: "t2",
        parent_id: "t0",
        phase: "sav_mutation",
        cycle: 2,
        split: "selection",
        action: { kind: "build_variant_fasta" },
        config: { search: { k: 2 } },
        metrics: { proteoform_pass_count: 90, confirmed_sav_count: 6 },
        artifacts: {},
        verdict: { kind: "adopted", reason: "adopted by server" },
        status: "ok",
      },
    ];

    const view = toRunView(
      inputs({
        status: jointStatus({
          run_id: "as-v2-pending-ws",
          harness: "v2",
          program_name: "sav_mutation",
          baseline_id: "t0",
          incumbent_id: "t2",
        }),
        worldState: null,
        trials: {
          harness: "v2",
          trials: v2Nodes as unknown as ReturnType<typeof inputs>["trials"] extends { trials: infer T } | null ? T : never,
          effects: [],
          evidence: {},
          selection_split: "selection",
        },
      }),
    );

    const byId = Object.fromEntries(view.trials.map((t) => [t.trialId, t]));
    expect(byId.t0.cycleId).toBe(0);
    expect(byId.t0.verdict).toBe("baseline");
    expect(byId.t1.becameIncumbent).toBe(false);
    expect(byId.t1.verdict).toBe("noise");
    expect(byId.t2.becameIncumbent).toBe(true);
    expect(byId.t2.isIncumbent).toBe(true);
    expect(byId.t2.verdict).toBe("resolved_gain");
  });
});
