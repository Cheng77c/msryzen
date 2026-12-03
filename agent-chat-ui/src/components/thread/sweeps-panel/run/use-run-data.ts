"use client";

/**
 * Every fetch the run page needs, polled at a cadence matched to how fast the
 * data changes; terminal runs slow to a minute. Returns the inputs of
 * `toRunView` plus the flags the page uses to tell "loading" from "empty".
 */
import { useMemo } from "react";
import {
  getCandidateModifications,
  getCycles,
  getHypotheses,
  getLog,
  getResults,
  getScratch,
  getSteering,
  getSweepStatus,
  getTrials,
} from "@/lib/sweep-api";
import type {
  CandidateModifications,
  HypothesisRow,
  ScratchEntry,
  SteeringEntry,
  SweepCycle,
  SweepResults,
  SweepStatus,
  TrialsView,
} from "@/lib/sweep-types";
import { usePollingFetch } from "../hooks/use-polling-fetch";
import { toRunView, type RunView } from "./run-view";

const LIVE = new Set(["RUNNING", "CREATED", "PAUSED"]);

export function useRunData(runId: string) {
  const status = usePollingFetch<SweepStatus | null>(() => getSweepStatus(runId), 4_000, [runId]);
  const live = !status.data || LIVE.has(status.data.state);
  const slow = (ms: number) => (live ? ms : 60_000);
  const log = usePollingFetch<string>(
    status.data?.state === "RUNNING" ? () => getLog(runId, 300) : null,
    4_000,
    [runId, status.data?.state],
  );

  const cycles = usePollingFetch<SweepCycle[]>(() => getCycles(runId), slow(5_000), [runId]);
  const trials = usePollingFetch<TrialsView>(() => getTrials(runId), slow(6_000), [runId]);
  const hypotheses = usePollingFetch<HypothesisRow[]>(() => getHypotheses(runId), slow(10_000), [runId]);
  const scratch = usePollingFetch<ScratchEntry[]>(() => getScratch(runId), slow(10_000), [runId]);
  const results = usePollingFetch<SweepResults | null>(() => getResults(runId), slow(10_000), [runId]);
  const candidates = usePollingFetch<CandidateModifications | null>(
    () => getCandidateModifications(runId),
    slow(15_000),
    [runId],
  );
  const steering = usePollingFetch<SteeringEntry[]>(() => getSteering(runId), slow(8_000), [runId]);

  const view: RunView | null = useMemo(
    () =>
      status.data
        ? toRunView({
            status: status.data,
            cycles: cycles.data,
            trials: trials.data,
            hypotheses: hypotheses.data,
            scratch: scratch.data,
            results: results.data,
            steering: steering.data,
          })
        : null,
    [
      status.data,
      cycles.data,
      trials.data,
      hypotheses.data,
      scratch.data,
      results.data,
      steering.data,
    ],
  );

  return {
    view,
    status,
    log,
    results: results.data,
    candidates: candidates.data,
    trialsView: trials.data,
    settled: {
      status: status.settled,
      cycles: cycles.settled,
      scratch: scratch.settled,
      results: results.settled,
      candidates: candidates.settled,
      trials: trials.settled,
    },
    refetch: {
      status: status.refetch,
      steering: steering.refetch,
    },
  };
}

export type RunData = ReturnType<typeof useRunData>;
