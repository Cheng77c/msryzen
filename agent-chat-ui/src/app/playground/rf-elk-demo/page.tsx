"use client";

// React Flow + elkjs hybrid spike.
// See /playground/dag-comparison for context.
//
// Trade-off vs reaflow: we keep React Flow as the renderer (same as BU
// today) and only swap the brain. ELK computes node positions AND edge
// waypoints; a custom edge component draws an SVG path from the
// waypoints. Largest user-visible improvement over plain dagre is that
// long skip-edges route through ELK's allocated channels instead of
// bezier-bowing through the node row.
//
// Strength: zero framework migration — every existing React Flow concept
// (custom nodes, drag, connect, MiniMap, Controls, …) keeps working.
// Cost: we maintain ~80 lines of glue (this file + the edge component).

import React, { useEffect, useMemo, useState } from "react";
import {
  ReactFlow,
  ReactFlowProvider,
  Background,
  BackgroundVariant,
  BaseEdge,
  Handle,
  Position,
  type Edge as RFEdge,
  type Node as RFNode,
  type EdgeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import ELK, { type ElkNode, type ElkExtendedEdge } from "elkjs/lib/elk.bundled.js";

import {
  DEMO_NODES,
  DEMO_EDGES,
  FAMILY_COLOR,
  NODE_W,
  NODE_H,
  CANVAS_BG,
  NODE_BG,
  NODE_BORDER,
  TEXT_INK,
  TEXT_MUTED,
  EDGE_STROKE,
  type Family,
} from "../_dag-demo/shared";
import { DemoHeader, DemoFooter } from "../_dag-demo/chrome";

// ── Custom node: same warm-parchment card ──────────────────────────────
type BuCardData = {
  family: Family;
  label: string;
  paramsCount: number;
};
function BuCardNode({ data }: { data: BuCardData }) {
  const palette = FAMILY_COLOR[data.family];
  return (
    <div
      style={{
        width: NODE_W,
        height: NODE_H,
        background: NODE_BG,
        border: `1px solid ${NODE_BORDER}`,
        borderRadius: 10,
        padding: "10px 12px 11px",
        fontFamily: "Inter, ui-sans-serif, system-ui, sans-serif",
        color: TEXT_INK,
        display: "flex",
        flexDirection: "column",
        gap: 4,
        boxShadow:
          "0 1px 2px rgba(20,20,19,0.04), 0 1px 1px rgba(20,20,19,0.03)",
        boxSizing: "border-box",
        position: "relative",
      }}
    >
      {/* React Flow requires at least one source + one target handle per
          node for edges to attach. Without these, edges silently don't
          render — which is why this demo showed nodes only on first try. */}
      <Handle
        type="target"
        position={Position.Left}
        style={{ opacity: 0, pointerEvents: "none" }}
      />
      <Handle
        type="source"
        position={Position.Right}
        style={{ opacity: 0, pointerEvents: "none" }}
      />
      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
        <span
          style={{
            width: 7,
            height: 7,
            borderRadius: 999,
            background: palette.border,
            boxShadow: `0 0 0 2.5px ${palette.soft}`,
            flexShrink: 0,
          }}
        />
        <span
          style={{
            fontSize: 10,
            fontWeight: 600,
            letterSpacing: "0.06em",
            textTransform: "uppercase",
            color: TEXT_MUTED,
          }}
        >
          {data.family}
        </span>
      </div>
      <div
        style={{
          fontFamily: 'Georgia, "Times New Roman", serif',
          fontSize: 13.5,
          fontWeight: 500,
          lineHeight: 1.2,
          letterSpacing: "-0.005em",
          whiteSpace: "nowrap",
          overflow: "hidden",
          textOverflow: "ellipsis",
        }}
      >
        {data.label}
      </div>
      <div
        style={{
          marginTop: "auto",
          fontFamily: 'ui-monospace, "JetBrains Mono", monospace',
          fontSize: 11,
          color: TEXT_MUTED,
        }}
      >
        {data.paramsCount} param{data.paramsCount === 1 ? "" : "s"}
      </div>
    </div>
  );
}

// ── Custom edge: render an SVG polyline from ELK waypoints ─────────────
// Path is built with `L` line segments + small chamfered corners using
// quadratic curves so the routing channels stay visible but the corners
// don't look brittle.
function elkPathFromWaypoints(points: Array<{ x: number; y: number }>): string {
  if (points.length === 0) return "";
  if (points.length === 1) return `M ${points[0].x},${points[0].y}`;
  const R = 10; // corner radius
  const cmds: string[] = [`M ${points[0].x},${points[0].y}`];
  for (let i = 1; i < points.length - 1; i++) {
    const prev = points[i - 1];
    const cur = points[i];
    const next = points[i + 1];
    // Distance from cur backwards (along prev→cur) and forwards (along cur→next).
    const back = Math.min(R, dist(prev, cur) / 2);
    const fwd = Math.min(R, dist(cur, next) / 2);
    const beforeCorner = pointBetween(cur, prev, back);
    const afterCorner = pointBetween(cur, next, fwd);
    cmds.push(`L ${beforeCorner.x},${beforeCorner.y}`);
    cmds.push(`Q ${cur.x},${cur.y} ${afterCorner.x},${afterCorner.y}`);
  }
  const last = points[points.length - 1];
  cmds.push(`L ${last.x},${last.y}`);
  return cmds.join(" ");
}
function dist(a: { x: number; y: number }, b: { x: number; y: number }) {
  return Math.hypot(b.x - a.x, b.y - a.y);
}
function pointBetween(
  from: { x: number; y: number },
  toward: { x: number; y: number },
  d: number,
) {
  const len = dist(from, toward) || 1;
  return {
    x: from.x + ((toward.x - from.x) * d) / len,
    y: from.y + ((toward.y - from.y) * d) / len,
  };
}

type ElkEdgeData = { waypoints: Array<{ x: number; y: number }> };
function ElkRoutedEdge({
  id,
  data,
  sourceX,
  sourceY,
  targetX,
  targetY,
  markerEnd,
}: EdgeProps) {
  const points = (data as ElkEdgeData | undefined)?.waypoints ?? [];
  // Fallback: if ELK didn't emit waypoints for this edge, just draw a
  // straight line between the React-Flow-computed handle endpoints so
  // the edge is still visible (rather than silently disappearing).
  const path =
    points.length >= 2
      ? elkPathFromWaypoints(points)
      : `M ${sourceX},${sourceY} L ${targetX},${targetY}`;
  return (
    <BaseEdge
      id={id}
      path={path}
      markerEnd={markerEnd}
      style={{
        stroke: EDGE_STROKE,
        strokeWidth: 1.5,
        strokeLinecap: "round",
        strokeLinejoin: "round",
        fill: "none",
        opacity: 0.85,
      }}
    />
  );
}
const EDGE_TYPES = { elkRouted: ElkRoutedEdge };

// ── ELK layout: positions + waypoints in one shot ──────────────────────
const elk = new ELK();
type LayoutOut = {
  positions: Map<string, { x: number; y: number }>;
  waypoints: Map<string, Array<{ x: number; y: number }>>;
};

async function runElkLayout(direction: "RIGHT" | "DOWN"): Promise<LayoutOut> {
  const graph: ElkNode = {
    id: "root",
    layoutOptions: {
      "elk.algorithm": "layered",
      "elk.direction": direction,
      "elk.edgeRouting": "ORTHOGONAL",
      "elk.layered.nodePlacement.strategy": "NETWORK_SIMPLEX",
      "elk.spacing.nodeNode": "60",
      "elk.layered.spacing.nodeNodeBetweenLayers": "100",
      "elk.spacing.edgeNode": "20",
      "elk.spacing.edgeEdge": "20",
    },
    children: DEMO_NODES.map((n) => ({ id: n.id, width: NODE_W, height: NODE_H })),
    edges: DEMO_EDGES.map(
      (e): ElkExtendedEdge => ({
        id: e.id,
        sources: [e.from],
        targets: [e.to],
      }),
    ),
  };

  const out = await elk.layout(graph);
  const positions = new Map<string, { x: number; y: number }>();
  for (const c of out.children ?? []) {
    positions.set(c.id, { x: c.x ?? 0, y: c.y ?? 0 });
  }
  const waypoints = new Map<string, Array<{ x: number; y: number }>>();
  for (const e of out.edges ?? []) {
    const pts: Array<{ x: number; y: number }> = [];
    for (const section of e.sections ?? []) {
      pts.push({ x: section.startPoint.x, y: section.startPoint.y });
      for (const bp of section.bendPoints ?? []) pts.push({ x: bp.x, y: bp.y });
      pts.push({ x: section.endPoint.x, y: section.endPoint.y });
    }
    waypoints.set(e.id, pts);
  }
  return { positions, waypoints };
}

// ── Page ────────────────────────────────────────────────────────────────
export default function RfElkDemoPage() {
  const [direction, setDirection] = useState<"RIGHT" | "DOWN">("RIGHT");
  const [layout, setLayout] = useState<LayoutOut | null>(null);

  useEffect(() => {
    let cancelled = false;
    void runElkLayout(direction).then((res) => {
      if (!cancelled) setLayout(res);
    });
    return () => {
      cancelled = true;
    };
  }, [direction]);

  const rfNodes: RFNode<BuCardData>[] = useMemo(() => {
    if (!layout) return [];
    return DEMO_NODES.map((n) => {
      const pos = layout.positions.get(n.id) ?? { x: 0, y: 0 };
      return {
        id: n.id,
        type: "buCard",
        position: pos,
        data: { family: n.family, label: n.label, paramsCount: n.paramsCount },
        draggable: false,
        selectable: false,
      };
    });
  }, [layout]);

  const rfEdges: RFEdge[] = useMemo(() => {
    if (!layout) return [];
    return DEMO_EDGES.map((e) => ({
      id: e.id,
      source: e.from,
      target: e.to,
      type: "elkRouted",
      data: { waypoints: layout.waypoints.get(e.id) ?? [] },
      // selectable: false,
    }));
  }, [layout]);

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
      <DemoHeader title="React Flow + ELK · fp-lfq-mbr">
        <label style={{ fontSize: 11, color: TEXT_MUTED }}>direction:</label>
        <select
          value={direction}
          onChange={(e) => setDirection(e.target.value as "RIGHT" | "DOWN")}
          style={{
            fontSize: 11,
            padding: "4px 8px",
            border: "1px solid #d1cfc5",
            borderRadius: 6,
            background: NODE_BG,
            color: TEXT_INK,
          }}
        >
          <option value="RIGHT">RIGHT</option>
          <option value="DOWN">DOWN</option>
        </select>
      </DemoHeader>
      <div style={{ flex: 1, position: "relative", overflow: "hidden" }}>
        <ReactFlowProvider>
          <ReactFlow
            nodes={rfNodes}
            edges={rfEdges}
            nodeTypes={{ buCard: BuCardNode }}
            edgeTypes={EDGE_TYPES}
            fitView
            fitViewOptions={{ padding: 0.2 }}
            proOptions={{ hideAttribution: true }}
            nodesDraggable={false}
            nodesConnectable={false}
            elementsSelectable={false}
          >
            <Background
              variant={BackgroundVariant.Dots}
              gap={22}
              size={1.1}
              color="#bcb8a9"
            />
          </ReactFlow>
        </ReactFlowProvider>
      </div>
      <DemoFooter />
    </div>
  );
}
