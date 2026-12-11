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
  getEvidence,
  getHypotheses,
  getLog,
  getResults,
  getScratch,
  getSteering,
  getSweepStatus,
  getTrials,
  getWorldState,
} from "@/lib/sweep-api";
import type {
  CandidateModifications,
  HarnessEvidenceResponse,
  HypothesisRow,
  ScratchEntry,
  SteeringEntry,
  SweepCycle,
  SweepResults,
  SweepStatus,
  TrialsView,
  WorldStateSnapshot,
} from "@/lib/sweep-types";
import { useToolRegistrySnapshot } from "@/lib/tool-registry/useToolRegistry";
import { usePollingFetch } from "../hooks/use-polling-fetch";
import { isHarnessV2 } from "./harness-helpers";
import { toRunView, type RunView } from "./run-view";

const LIVE = new Set(["RUNNING", "CREATED", "PAUSED"]);

const matchRun = <T extends { run_id: string }>(
  data: T | null,
  runId: string,
  enabled = true,
): T | null => (enabled && data?.run_id === runId ? data : null);

export function useRunData(runId: string) {
  const status = usePollingFetch<SweepStatus | null>(() => getSweepStatus(runId), 4_000, [runId], runId);
  const currentStatus = matchRun(status.data, runId);
  const live = !currentStatus || LIVE.has(currentStatus.state);
  const slow = (ms: number) => (live ? ms : 60_000);
  const log = usePollingFetch<string>(
    currentStatus?.state === "RUNNING" ? () => getLog(runId, 300) : null,
    4_000,
    [runId, currentStatus?.state],
    runId,
  );

  const cycles = usePollingFetch<SweepCycle[]>(() => getCycles(runId), slow(5_000), [runId], runId);
  const trials = usePollingFetch<TrialsView>(() => getTrials(runId), slow(6_000), [runId], runId);
  const hypotheses = usePollingFetch<HypothesisRow[]>(() => getHypotheses(runId), slow(10_000), [runId], runId);
  const scratch = usePollingFetch<ScratchEntry[]>(() => getScratch(runId), slow(10_000), [runId], runId);
  const results = usePollingFetch<SweepResults | null>(() => getResults(runId), slow(10_000), [runId], runId);
  const candidates = usePollingFetch<CandidateModifications | null>(
    () => getCandidateModifications(runId),
    slow(15_000),
    [runId],
    runId,
  );
  const steering = usePollingFetch<SteeringEntry[]>(() => getSteering(runId), slow(8_000), [runId], runId);
  const isV2 = isHarnessV2(currentStatus);
  const worldState = usePollingFetch<WorldStateSnapshot | null>(
    isV2 ? () => getWorldState(runId) : null,
    slow(5_000),
    [runId, isV2],
    runId,
  );
  const evidence = usePollingFetch<HarnessEvidenceResponse | null>(
    isV2 ? () => getEvidence(runId) : null,
    slow(6_000),
    [runId, isV2],
    runId,
  );

  const currentWorldState = matchRun(worldState.data, runId, isV2);
  const currentEvidence = matchRun(evidence.data, runId, isV2);
  const registrySnap = useToolRegistrySnapshot();

  const view: RunView | null = useMemo(
    () =>
      currentStatus
        ? toRunView(
            {
              status: currentStatus,
              cycles: cycles.data,
              trials: trials.data,
              hypotheses: hypotheses.data,
              scratch: scratch.data,
              results: results.data,
              steering: steering.data,
              worldState: currentWorldState,
            },
            registrySnap,
          )
        : null,
    [
      currentStatus,
      cycles.data,
      trials.data,
      hypotheses.data,
      scratch.data,
      results.data,
      steering.data,
      currentWorldState,
      registrySnap,
    ],
  );

  const scopedStatus = useMemo(() => ({ ...status, data: currentStatus }), [status, currentStatus]);

  return {
    view,
    status: scopedStatus,
    log,
    results: results.data,
    candidates: candidates.data,
    trialsView: trials.data,
    worldState: currentWorldState,
    evidence: currentEvidence,
    settled: {
      status: status.settled,
      cycles: cycles.settled,
      scratch: scratch.settled,
      results: results.settled,
      candidates: candidates.settled,
      trials: trials.settled,
      worldState: isV2 && worldState.settled,
      evidence: isV2 && evidence.settled,
    },
    refetch: {
      status: status.refetch,
      steering: steering.refetch,
    },
  };
}

export type RunData = ReturnType<typeof useRunData>;
