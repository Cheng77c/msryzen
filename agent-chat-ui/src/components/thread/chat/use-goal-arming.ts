"use client";

import { useEffect, useRef, useState } from "react";

import { OPEN_GOAL_STATUSES } from "@/lib/goal-api";

import { useThreadGoal } from "./useThreadGoal";

/**
 * Goal-mode arming for the composer (docs/design/goal-mode.md §3.5): the toggle,
 * the open-goal state, and the pending-send bookkeeping that disarms the toggle
 * once the server has accepted the goal-bearing message.
 */
export function useGoalArming(threadId: string | null, lastSentId?: string | null) {
  const goalState = useThreadGoal(threadId);
  const goalOpen = !!goalState.goal && OPEN_GOAL_STATUSES.has(goalState.goal.status);
  const [goalArmed, setGoalArmed] = useState(false);
  const pendingGoalIdRef = useRef<string | null>(null);
  useEffect(() => {
    if (!goalArmed) pendingGoalIdRef.current = null;
    else if (pendingGoalIdRef.current && lastSentId === pendingGoalIdRef.current) {
      pendingGoalIdRef.current = null;
      setGoalArmed(false);
    }
  }, [goalArmed, lastSentId]);
  return { goalState, goalOpen, goalArmed, setGoalArmed, pendingGoalIdRef };
}
