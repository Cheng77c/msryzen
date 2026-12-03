// Panel plugin interface — describes the per-pipeline-family extensions that
// a BasePanel host accepts. Top-down and (future) bottom-up panels each
// provide a concrete PanelPlugin and let BasePanel handle the generic
// chrome (canvas + toolbar + inspector + palette).
//
// Phase 1 status: interface ratified, not yet enforced by a generic
// BasePanel host. TopDownPanel.tsx
// remains the only consumer of the top-down plugin until Phase 2 extracts
// the host. Defining the contract now anchors the bottom-up Phase 2 work
// against a stable surface.

import type { ComponentType, ReactNode } from "react";
import type { TreeNode } from "@/hooks/useTreePoller";

/** A tool entry rendered in the palette (drag source for new draft nodes). */
export interface ToolSpec {
  /** Canonical tool id, matches what the agent / draft API uses. */
  id: string;
  /** User-facing label. */
  label: string;
  /** Coarse grouping used by `Palette.groupBy === "family"`. */
  family?: string;
  /** Optional richer grouping used by `Palette.groupBy === "scenario"`. */
  scenario?: string;
  /** Optional one-line description shown on hover / in the side rail. */
  description?: string;
  /** Set when the tool cannot run here; the palette greys it and says why. */
  unavailableReason?: string;
}

/** A pre-baked DAG fragment users can stamp into the canvas. */
export interface TemplateSpec {
  id: string;
  label: string;
  family?: string;
  scenario?: string;
  description?: string;
  /** Tools required by this template — surfaced for drop validation and
   *  for showing prerequisites in the palette. */
  toolIds: string[];
}

export type PaletteGroupBy = "family" | "scenario";

export interface PaletteConfig {
  tools: ToolSpec[];
  templates: TemplateSpec[];
  groupBy: PaletteGroupBy;
}

/** Pluggable node renderer used in place of the default node card. */
export type NodeRenderer = (node: TreeNode) => ReactNode;

/** Inspector tab descriptor — order is meaningful (left → right). */
export interface InspectorTabConfig {
  /** Stable identifier (used for default-tab selection / persistence). */
  id: string;
  label: string;
  /** Lazily resolved tab body. Receives the currently inspected node so
   *  the same component can be reused across panels with minor variations. */
  render: ComponentType<{ node: TreeNode }>;
}

/**
 * Concrete pipeline-family customization passed to the eventual generic
 * BasePanel host. Phase 1 ships the interface; Phase 2 wires up the
 * top-down implementation; bottom-up follows in Phase 3.
 */
export interface PanelPlugin {
  /** Stable id, e.g. "top-down" or "bottom-up". */
  id: string;
  palette: PaletteConfig;
  nodeRenderer?: NodeRenderer;
  inspectorTabs: InspectorTabConfig[];
  /** Whitelist of tool ids this panel accepts for drag-drop / palette /
   *  draft validation. Mirrors palette.tools for now; kept separate so
   *  alias / deprecated tools can be accepted without being palette-visible. */
  acceptedTools: Set<string>;
}
