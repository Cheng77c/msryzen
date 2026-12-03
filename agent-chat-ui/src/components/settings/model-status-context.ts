"use client";

import { createContext, useContext } from "react";
import type { ModelConfigState, ModelStatusReason } from "@/lib/models";

export interface ModelStatusContextValue {
  checked: boolean;
  usable: boolean;
  statusReason: ModelStatusReason | null;
  firstRunOpen: boolean;
  applyConfig: (cfg: ModelConfigState) => void;
  refresh: () => Promise<void>;
}

const DEFAULT_MODEL_STATUS: ModelStatusContextValue = {
  checked: false,
  usable: true,
  statusReason: null,
  firstRunOpen: false,
  applyConfig: () => {},
  refresh: async () => {},
};

export const ModelStatusContext = createContext<ModelStatusContextValue>(DEFAULT_MODEL_STATUS);

export const useModelStatus = (): ModelStatusContextValue => useContext(ModelStatusContext);
