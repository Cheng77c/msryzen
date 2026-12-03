"use client";

import { createContext, useContext } from "react";

/** Opens the workspace dock Jobs tab focused on a specific background job id. */
const JobOpenContext = createContext<((jobId: string) => void) | null>(null);

export const JobOpenProvider = JobOpenContext.Provider;

export const useJobOpen = (): ((jobId: string) => void) | null =>
  useContext(JobOpenContext);
