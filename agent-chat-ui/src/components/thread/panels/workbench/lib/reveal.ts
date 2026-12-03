// Keeping the graph in view above the inspector drawer, which is drawn over
// the canvas's bottom `inset` pixels. Pure, so jsdom can test what the X6
// canvas does with it.

export type Rect = { x: number; y: number; width: number; height: number };
/** Screen = graph × scale + (tx, ty) — X6's own transform. */
export type View = { scale: number; tx: number; ty: number };

/** Below this a card's text is no longer readable: past it the whole graph is
 *  not forced into view, only the selected step. */
export const MIN_FRAME_SCALE = 0.5;

/** Pan that brings [lo, hi] inside [a, b] (its start, if it cannot fit). */
const shift = (lo: number, hi: number, a: number, b: number) =>
  hi - lo > b - a ? a - lo : lo < a ? a - lo : hi > b ? b - hi : 0;

/** Pan that closes an empty strip on one side while the rest overflows the
 *  other — shows more of an overflowing graph without hiding anything shown. */
const fill = (lo: number, hi: number, a: number, b: number) =>
  lo < a && hi < b ? Math.min(a - lo, b - hi) : hi > b && lo > a ? -Math.min(hi - b, lo - a) : 0;

/**
 * The view to switch to so the graph sits in the part of the canvas the drawer
 * leaves (inset by `margin`), or null to leave the view alone.
 *
 * - Every node already inside → null. Asking again changes nothing, so framing
 *   never drifts the way a pan-per-selection did.
 * - The graph fits at the current scale → the smallest pan that brings it in.
 * - It fits only smaller (not below MIN_FRAME_SCALE) → zoom out, centred.
 * - It is too big even then → shrink to MIN_FRAME_SCALE, close any empty strip,
 *   and keep `focus` (the selected step) in view.
 *
 * Never zooms in: a user who zoomed out keeps that.
 */
export function frameView({
  nodes,
  focus,
  view,
  width,
  height,
  inset,
  margin = 24,
  minScale = MIN_FRAME_SCALE,
}: {
  nodes: readonly Rect[];
  focus: Rect | null;
  view: View;
  width: number;
  height: number;
  inset: number;
  margin?: number;
  minScale?: number;
}): View | null {
  const x0 = margin;
  const x1 = width - margin;
  const y0 = margin;
  const y1 = height - inset - margin;
  if (nodes.length === 0 || x1 <= x0 || y1 <= y0) return null;

  const { scale: s, tx, ty } = view;
  const inside = (r: Rect) =>
    r.x * s + tx >= x0 && (r.x + r.width) * s + tx <= x1 &&
    r.y * s + ty >= y0 && (r.y + r.height) * s + ty <= y1;
  if (nodes.every(inside)) return null;

  const bx = Math.min(...nodes.map((n) => n.x));
  const by = Math.min(...nodes.map((n) => n.y));
  const bw = Math.max(...nodes.map((n) => n.x + n.width)) - bx;
  const bh = Math.max(...nodes.map((n) => n.y + n.height)) - by;
  const fit = Math.min(s, 1, (x1 - x0) / bw, (y1 - y0) / bh);

  if (fit >= Math.min(minScale, s)) {
    if (fit < s) {
      return {
        scale: fit,
        tx: x0 + (x1 - x0 - bw * fit) / 2 - bx * fit,
        ty: y0 + (y1 - y0 - bh * fit) / 2 - by * fit,
      };
    }
    return {
      scale: s,
      tx: tx + shift(bx * s + tx, (bx + bw) * s + tx, x0, x1),
      ty: ty + shift(by * s + ty, (by + bh) * s + ty, y0, y1),
    };
  }

  // Too big to show whole at a readable size.
  const s2 = Math.min(s, minScale);
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  let ntx = cx - ((cx - tx) / s) * s2;
  let nty = cy - ((cy - ty) / s) * s2;
  ntx += fill(bx * s2 + ntx, (bx + bw) * s2 + ntx, x0, x1);
  nty += fill(by * s2 + nty, (by + bh) * s2 + nty, y0, y1);
  if (focus) {
    ntx += shift(focus.x * s2 + ntx, (focus.x + focus.width) * s2 + ntx, x0, x1);
    nty += shift(focus.y * s2 + nty, (focus.y + focus.height) * s2 + nty, y0, y1);
  }
  if (s2 === s && Math.abs(ntx - tx) < 0.5 && Math.abs(nty - ty) < 0.5) return null;
  return { scale: s2, tx: ntx, ty: nty };
}
