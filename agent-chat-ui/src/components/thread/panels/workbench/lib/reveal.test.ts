// Keeping the graph in view above the inspector drawer, which covers the
// canvas's bottom `inset` pixels. The old rule panned the selected node clear
// of the drawer and never panned back, so every node added (and selected)
// pushed the earlier ones further off the canvas — in a real browser four
// stamped nodes left three of them there after the drawer closed.
import { describe, expect, it } from "vitest";

import { frameView, type Rect, type View } from "./reveal";

const node = (x: number, y = 0): Rect => ({ x, y, width: 210, height: 100 });
const W = 696; // the side panel's canvas at 1920×1080
const H = 800;
const D = 360; // the drawer's height
const M = 24;

/** Every node's on-screen box inside the part of the canvas the drawer leaves. */
function allInside(nodes: Rect[], v: View, inset: number): boolean {
  return nodes.every((n) => {
    const l = n.x * v.scale + v.tx;
    const t = n.y * v.scale + v.ty;
    return (
      l >= M - 1e-6 && l + n.width * v.scale <= W - M + 1e-6 &&
      t >= M - 1e-6 && t + n.height * v.scale <= H - inset - M + 1e-6
    );
  });
}

describe("frameView", () => {
  it("leaves the view alone when every node is already clear of the drawer", () => {
    expect(
      frameView({ nodes: [node(0)], focus: node(0), view: { scale: 1, tx: 40, ty: 40 }, width: W, height: H, inset: D }),
    ).toBeNull();
  });

  it("pans by the least amount when the graph fits at the current scale", () => {
    const nodes = [node(0), node(0, 200)];
    const next = frameView({
      nodes, focus: nodes[1], view: { scale: 1, tx: 100, ty: 200 }, width: W, height: H, inset: D,
    });
    // Bottom edge was at 500, the uncovered part ends at 416.
    expect(next).toEqual({ scale: 1, tx: 100, ty: 116 });
  });

  it("brings back nodes panned off the canvas once the drawer closes", () => {
    const nodes = [node(0), node(330)];
    const next = frameView({
      nodes, focus: null, view: { scale: 1, tx: -500, ty: 100 }, width: W, height: H, inset: 0,
    })!;
    expect(next).toEqual({ scale: 1, tx: M, ty: 100 });
    expect(allInside(nodes, next, 0)).toBe(true);
  });

  it("zooms out, centred above the drawer, when that is what it takes to show every node", () => {
    const nodes = [node(0), node(0, 330)];
    const next = frameView({
      nodes, focus: nodes[1], view: { scale: 1, tx: 100, ty: 100 }, width: W, height: H, inset: D,
    })!;
    expect(next.scale).toBeCloseTo((H - D - 2 * M) / 430);
    expect(allInside(nodes, next, D)).toBe(true);
  });

  it("never zooms in", () => {
    const nodes = [node(0)];
    const next = frameView({
      nodes, focus: null, view: { scale: 0.6, tx: -300, ty: 100 }, width: W, height: H, inset: 0,
    })!;
    expect(next.scale).toBe(0.6);
    expect(allInside(nodes, next, 0)).toBe(true);
  });

  it("stops at half size for a graph too wide to show whole, keeping the selected node in view", () => {
    const nodes = [node(0), node(330), node(660), node(990), node(1320)];
    const next = frameView({
      nodes, focus: nodes[4], view: { scale: 1, tx: -1200, ty: 100 }, width: W, height: H, inset: D,
    })!;
    expect(next.scale).toBe(0.5);
    expect(allInside([nodes[4]], next, D)).toBe(true);
    // No empty strip is left on the right while the chain runs off the left.
    expect(1530 * 0.5 + next.tx).toBeCloseTo(W - M);
  });

  it("has nothing to frame on an empty canvas", () => {
    expect(
      frameView({ nodes: [], focus: null, view: { scale: 1, tx: 0, ty: 0 }, width: W, height: H, inset: D }),
    ).toBeNull();
  });

  it("adding nodes one by one with the drawer open, then closing it, leaves every node in view", () => {
    // What the browser does: each stamped node is placed 330 px right of the
    // last and selected, which opens the drawer; then the drawer is closed.
    let view: View = { scale: 1, tx: 243, ty: 250 };
    const nodes: Rect[] = [];
    for (let i = 0; i < 4; i++) {
      nodes.push(node(i * 330));
      view = frameView({ nodes, focus: nodes[i], view, width: W, height: H, inset: D }) ?? view;
      expect(allInside([nodes[i]], view, D)).toBe(true);
    }
    view = frameView({ nodes, focus: null, view, width: W, height: H, inset: 0 }) ?? view;
    expect(allInside(nodes, view, 0)).toBe(true);
  });
});
