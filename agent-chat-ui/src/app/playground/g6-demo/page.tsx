"use client";

// AntV G6 5.x spike.
// See /playground/dag-comparison for context.
//
// Trade-off vs reaflow: G6 ships its own renderer (canvas/SVG/webgl).
// We hand it a div ref and a `data + layout + node + edge` config; it
// renders everything. Custom HTML nodes are supported via `type: "html"`
// — used here to keep the same warm-parchment card across all demos.
//
// Strength: G6 has both DAG layout (dagre, antv-dagre) AND a polyline
// edge type with built-in rounded corners + obstacle-aware routing. The
// closest thing to "production-grade DAG out of the box" on the JS side.

import React, { useEffect, useRef, useState } from "react";
import { Graph } from "@antv/g6";

import {
  DEMO_NODES,
  DEMO_EDGES,
  FAMILY_COLOR,
  CANVAS_BG,
  NODE_BG,
  NODE_BORDER,
  TEXT_INK,
  TEXT_MUTED,
  EDGE_STROKE,
  NODE_W,
  NODE_H,
} from "../_dag-demo/shared";
import { DemoHeader, DemoFooter } from "../_dag-demo/chrome";

export default function G6DemoPage() {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const graphRef = useRef<Graph | null>(null);
  const [rankdir, setRankdir] = useState<"LR" | "TB">("LR");

  useEffect(() => {
    if (!containerRef.current) return;

    const graph = new Graph({
      container: containerRef.current,
      autoFit: "view",
      data: {
        nodes: DEMO_NODES.map((n) => ({
          id: n.id,
          data: {
            family: n.family,
            label: n.label,
            paramsCount: n.paramsCount,
          },
          style: {
            x: 0,
            y: 0,
            size: [NODE_W, NODE_H],
          },
        })),
        edges: DEMO_EDGES.map((e) => ({
          id: e.id,
          source: e.from,
          target: e.to,
        })),
      },
      node: {
        // HTML node lets us render the same warm-parchment card the other
        // demos use, so any visual difference is genuinely G6's layout/
        // routing rather than chrome drift.
        type: "html",
        style: {
          size: [NODE_W, NODE_H],
          innerHTML: (datum: {
            data?: {
              family?: keyof typeof FAMILY_COLOR;
              label?: string;
              paramsCount?: number;
            };
          }) => {
            const family = datum.data?.family ?? "report";
            const palette = FAMILY_COLOR[family];
            const label = datum.data?.label ?? "";
            const pc = datum.data?.paramsCount ?? 0;
            return `<div style="
              width: ${NODE_W}px;
              height: ${NODE_H}px;
              background: ${NODE_BG};
              border: 1px solid ${NODE_BORDER};
              border-radius: 10px;
              padding: 10px 12px 11px;
              font-family: Inter, ui-sans-serif, system-ui, sans-serif;
              color: ${TEXT_INK};
              display: flex;
              flex-direction: column;
              gap: 4px;
              box-shadow: 0 1px 2px rgba(20,20,19,0.04), 0 1px 1px rgba(20,20,19,0.03);
              box-sizing: border-box;
            ">
              <div style="display:flex; align-items:center; gap:6px;">
                <span style="width:7px; height:7px; border-radius:999px; background:${palette.border}; box-shadow: 0 0 0 2.5px ${palette.soft}; flex-shrink:0;"></span>
                <span style="font-size:10px; font-weight:600; letter-spacing:0.06em; text-transform:uppercase; color:${TEXT_MUTED};">${family}</span>
              </div>
              <div style="font-family: Georgia, 'Times New Roman', serif; font-size:13.5px; font-weight:500; line-height:1.2; letter-spacing:-0.005em; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${label}</div>
              <div style="margin-top:auto; font-family: ui-monospace, 'JetBrains Mono', monospace; font-size:11px; color:${TEXT_MUTED};">${pc} param${pc === 1 ? "" : "s"}</div>
            </div>`;
          },
        },
      },
      edge: {
        // polyline edge = orthogonal segments with optional rounded
        // corners. G6 handles obstacle routing when `routeRadius` is set
        // and the polyline is built via its internal A* router.
        type: "polyline",
        style: {
          stroke: EDGE_STROKE,
          lineWidth: 1.5,
          radius: 14,
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          router: { type: "orth", padding: 12 } as any,
          endArrow: false,
        },
      },
      layout: {
        type: "antv-dagre",
        rankdir,
        nodesep: 36,
        ranksep: 90,
        controlPoints: true, // emit waypoints so polyline router can use them
      },
      behaviors: ["zoom-canvas", "drag-canvas"],
      zoomRange: [0.4, 2.5],
    });

    graph
      .render()
      .catch((err) => console.error("g6 render failed", err));

    graphRef.current = graph;
    return () => {
      graph.destroy();
      graphRef.current = null;
    };
  }, [rankdir]);

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        background: CANVAS_BG,
        display: "flex",
        flexDirection: "column",
        fontFamily: "Inter, ui-sans-serif, system-ui, sans-serif",
      }}
    >
      <DemoHeader title="AntV G6 · fp-lfq-mbr">
        <label style={{ fontSize: 11, color: TEXT_MUTED }}>rankdir:</label>
        <select
          value={rankdir}
          onChange={(e) => setRankdir(e.target.value as "LR" | "TB")}
          style={{
            fontSize: 11,
            padding: "4px 8px",
            border: "1px solid #d1cfc5",
            borderRadius: 6,
            background: NODE_BG,
            color: TEXT_INK,
          }}
        >
          <option value="LR">LR</option>
          <option value="TB">TB</option>
        </select>
      </DemoHeader>
      <div
        ref={containerRef}
        style={{ flex: 1, position: "relative", overflow: "hidden" }}
      />
      <DemoFooter />
    </div>
  );
}
