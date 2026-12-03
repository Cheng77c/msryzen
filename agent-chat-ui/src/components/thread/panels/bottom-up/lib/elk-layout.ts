/**
 * Layered left-to-right DAG layout for the Bottom-up X6 canvas.
 *
 * Pure-JS longest-path layering — deterministic, synchronous, no Web
 * Worker. (We previously used elkjs, but its bundled worker hangs in the
 * Next.js browser bundle: `elk.layout()` never resolves, so "Reset
 * layout" silently did nothing.) For these small pipeline DAGs a simple
 * layered placement is more than enough; we don't need ELK's crossing
 * minimisation.
 *
 * Run only when the caller asks: mount-with-no-positions, template load,
 * or the "Reset layout" toolbar action. Manual drags stay authoritative
 * otherwise.
 *
 * Spec: docs/design/bottom-up-multi-tab-x6.md §7.
 */
// X6Canvas only re-exported these from the workbench card; import them there
// directly now that the legacy bottom-up shell is gone.
import { NODE_W, NODE_H } from "../../workbench/node/NodeCard";
import type { Step, Edge as BuEdge } from "./nodeFromTool";

const COL_GAP = 84; // horizontal gap between layers
const ROW_GAP = 48; // vertical gap between nodes in a layer

export function elkLayout(
  steps: Step[],
  edges: BuEdge[],
): Record<string, { x: number; y: number }> {
  if (steps.length === 0) return {};

  const ids = steps.map((s) => s.step_id);
  const idSet = new Set(ids);
  // Keep only edges whose endpoints both exist.
  const validEdges = edges.filter((e) => idSet.has(e.from) && idSet.has(e.to));

  const parents = new Map<string, string[]>();
  const children = new Map<string, string[]>();
  for (const id of ids) {
    parents.set(id, []);
    children.set(id, []);
  }
  for (const e of validEdges) {
    children.get(e.from)!.push(e.to);
    parents.get(e.to)!.push(e.from);
  }

  // Longest-path layering. layer = max(parent layer) + 1; roots at 0.
  // Iterate to a fixpoint (handles any topo order; DAG guaranteed acyclic
  // by the editor's cycle check, but we cap iterations defensively).
  const layer = new Map<string, number>();
  for (const id of ids) layer.set(id, 0);
  const maxIter = ids.length + 1;
  for (let iter = 0; iter < maxIter; iter++) {
    let changed = false;
    for (const e of validEdges) {
      const want = layer.get(e.from)! + 1;
      if (want > layer.get(e.to)!) {
        layer.set(e.to, want);
        changed = true;
      }
    }
    if (!changed) break;
  }

  // Bucket nodes by layer, preserving step insertion order within a layer.
  const byLayer = new Map<number, string[]>();
  let maxLayer = 0;
  for (const id of ids) {
    const l = layer.get(id)!;
    maxLayer = Math.max(maxLayer, l);
    if (!byLayer.has(l)) byLayer.set(l, []);
    byLayer.get(l)!.push(id);
  }

  // Tallest layer drives vertical centering so the graph reads balanced.
  let maxRows = 0;
  for (const [, nodes] of byLayer) maxRows = Math.max(maxRows, nodes.length);
  const colW = NODE_W + COL_GAP;
  const rowH = NODE_H + ROW_GAP;
  const totalH = maxRows * rowH;

  const positions: Record<string, { x: number; y: number }> = {};
  for (let l = 0; l <= maxLayer; l++) {
    const nodes = byLayer.get(l) ?? [];
    const colH = nodes.length * rowH;
    const yStart = (totalH - colH) / 2; // center this column vertically
    nodes.forEach((id, i) => {
      positions[id] = { x: l * colW, y: yStart + i * rowH };
    });
  }
  return positions;
}
