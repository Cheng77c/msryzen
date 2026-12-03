"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { fetchGoal, type GoalResponse } from "@/lib/goal-api";
import { useStreamContext } from "@/providers/Stream";
import { useThreadActivity } from "@/providers/ThreadActivity";

const EMPTY: GoalResponse = { goal: null, available: false };

export function useThreadGoal(threadId: string | null) {
  const stream = useStreamContext();
  const { focus, goalSignal } = useThreadActivity();
  const focusGoalVersion = focus?.thread_id === threadId ? (focus.goal?.version ?? null) : null;
  const [state, setState] = useState<GoalResponse>(EMPTY);
  const current = useRef(threadId);
  current.current = threadId;
  const seq = useRef(0);

  const refresh = useCallback(async () => {
    const asked = threadId;
    const mine = ++seq.current;
    if (!asked) {
      setState(EMPTY);
      return;
    }
    try {
      const next = await fetchGoal(asked);
      if (current.current === asked && seq.current === mine) setState(next);
    } catch {
      /* backend unreachable: keep what we have */
    }
  }, [threadId]);

  useEffect(() => {
    setState(EMPTY);
  }, [threadId]);

  useEffect(() => {
    void refresh();
  }, [refresh, stream.isLoading, focusGoalVersion, goalSignal]);

  return { ...state, refresh, setState };
}
