// Viewer registry — artifact type → the component that shows it (design §11).
//
// Lookup follows the backend's type rule (service/artifact_types.py: one
// level of refinement): the exact type, then its parent (`a.b` → `a`), then
// the default table preview. A tool pack may name a viewer, but only one
// registered here; packs never ship frontend code.
//
// Phase 4: the backend now declares, per product, which viewers can show it
// (`GET /node-artifacts` → `viewers: [{id, available}]`, in preference order).
// `pickViewer` takes the first one that is available and registered here; the
// type-keyed `viewerFor` stays as the fallback when that answer is missing.
// Not mapped: `image` (node outputs have no raw-file URL for an <img>).
import { createElement, Fragment, type ComponentType } from "react";

import type { ArtifactViewer } from "@/lib/node-output";
import { OutputPreview } from "../../bottom-up/plugins/inspectorTabs";
import { FactsSection } from "../inspector/FactsSection";
import { OpenInViewer } from "./OpenInViewer";

/** What a viewer is given: the run node and its output files. `showFacts` is
 *  false where the facts are already on screen above the viewer. */
export type ViewerProps = {
  nodeId: string | null;
  outputFiles: string[];
  showFacts?: boolean;
};
export type Viewer = ComponentType<ViewerProps>;

/** Table preview with the run's result facts above it. */
export function TableWithFactsViewer(props: ViewerProps) {
  return createElement(
    Fragment,
    null,
    props.showFacts === false ? null : createElement(FactsSection, { nodeId: props.nodeId }),
    createElement(OutputPreview, props),
  );
}

/** Facts, the "open in viewer" button, and the table underneath. */
export function ViewerTdViewer(props: ViewerProps) {
  return createElement(
    Fragment,
    null,
    props.showFacts === false ? null : createElement(FactsSection, { nodeId: props.nodeId }),
    props.nodeId ? createElement(OpenInViewer, { nodeId: props.nodeId }) : null,
    createElement(OutputPreview, props),
  );
}

export const DEFAULT_VIEWER: Viewer = OutputPreview;

const viewers = new Map<string, Viewer>([
  ["psm_tsv", TableWithFactsViewer],
  ["protein_tsv", TableWithFactsViewer],
]);

export function registerViewer(typeId: string, component: Viewer): void {
  viewers.set(typeId, component);
}

export function viewerFor(typeId: string | null | undefined): Viewer {
  if (!typeId) return DEFAULT_VIEWER;
  const dot = typeId.lastIndexOf(".");
  const parent = dot > 0 ? typeId.slice(0, dot) : null;
  return viewers.get(typeId) ?? (parent ? viewers.get(parent) : undefined) ?? DEFAULT_VIEWER;
}

// Viewer id → component. The ids are the ones the backend may name
// (`artifact_types.KNOWN_VIEWERS`); an id with no entry here is skipped.
const byId = new Map<string, Viewer>([
  ["viewer-td", ViewerTdViewer],
  ["facts_table", TableWithFactsViewer],
  ["table", OutputPreview],
]);

export function registerViewerId(viewerId: string, component: Viewer): void {
  byId.set(viewerId, component);
}

export function viewerById(viewerId: string): Viewer | undefined {
  return byId.get(viewerId);
}

/** The first declared viewer that is available and registered, else null. */
export function pickViewer(declared: ArtifactViewer[] | undefined): { id: string; component: Viewer } | null {
  for (const v of declared ?? []) {
    const component = v.available ? byId.get(v.id) : undefined;
    if (component) return { id: v.id, component };
  }
  return null;
}
