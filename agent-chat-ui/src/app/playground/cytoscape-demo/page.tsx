"use client";

// Cytoscape.js + cytoscape-dagre spike.
// See /playground/dag-comparison for context.
//
// Trade-off vs reaflow: cytoscape is render-agnostic of React (we mount
// it onto a div with useRef). Node styling lives in cytoscape's CSS-like
// stylesheet API — we approximate the BU node card but lose the warm
// foreignObject HTML chrome (font / multi-line layout is harder).
// Strength: cytoscape-dagre + edge `taxi` routing gives clean orthogonal
// edges and the lineage highlight / neighborhood selection is one
// `cy.elements().neighborhood(node)` call.

import React, { useEffect, useMemo, useRef, useState } from "react";
import cytoscape, { type Core, type ElementDefinition } from "cytoscape";
import dagre from "cytoscape-dagre";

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
} from "../_dag-demo/shared";
import { DemoHeader, DemoFooter } from "../_dag-demo/chrome";

// Register once. cytoscape() complains on double-registration in HMR;
// guard with a module-level flag.
let dagreRegistered = false;
function ensureDagreRegistered() {
  if (dagreRegistered) return;
  cytoscape.use(dagre);
  dagreRegistered = true;
}

export default function CytoscapeDemoPage() {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<Core | null>(null);
  const [rankDir, setRankDir] = useState<"LR" | "TB">("LR");

  // Build cytoscape elements from the shared topology.
  const elements: ElementDefinition[] = useMemo(() => {
    const out: ElementDefinition[] = [];
    for (const n of DEMO_NODES) {
      const palette = FAMILY_COLOR[n.family];
      out.push({
        data: {
          id: n.id,
          label: n.label,
          family: n.family,
          subtitle: `${n.paramsCount} param${n.paramsCount === 1 ? "" : "s"}`,
          dotColor: palette.border,
          dotSoft: palette.soft,
        },
      });
    }
    for (const e of DEMO_EDGES) {
      out.push({ data: { id: e.id, source: e.from, target: e.to } });
    }
    return out;
  }, []);

  useEffect(() => {
    if (!containerRef.current) return;
    ensureDagreRegistered();

    const cy = cytoscape({
      container: containerRef.current,
      elements,
      layout: {
        name: "dagre",
        // dagre options live alongside the cytoscape layout name.
        // rankDir LR mirrors reaflow direction="RIGHT".
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        rankDir,
        nodeSep: 60,
        rankSep: 100,
        edgeSep: 20,
      } as unknown as cytoscape.LayoutOptions,
      style: [
        {
          selector: "node",
          style: {
            shape: "round-rectangle",
            width: 200,
            height: 78,
            "background-color": NODE_BG,
            "border-width": 1,
            "border-color": NODE_BORDER,
            "border-style": "solid",
            label: "data(label)",
            "text-valign": "center",
            "text-halign": "center",
            "text-wrap": "wrap",
            "text-max-width": "180px",
            "font-family": "Georgia, serif",
            "font-size": "13px",
            "font-weight": 500,
            color: TEXT_INK,
            padding: "10px",
          },
        },
        // Family chip — left border thickened and tinted by data.dotColor.
        // Cytoscape supports the per-side border CSS but @types/cytoscape
        // doesn't declare it, so the cast is intentional.
        {
          selector: "node",
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          style: {
            "border-left-width": 4,
            "border-left-color": "data(dotColor)",
            // eslint-disable-next-line @typescript-eslint/no-explicit-any
          } as any,
        },
        {
          selector: "edge",
          style: {
            width: 1.5,
            "line-color": EDGE_STROKE,
            "curve-style": "taxi",
            // taxi-direction `auto` picks horizontal-first when rankDir=LR;
            // gives the orthogonal "channel routing" feel that's the whole
            // reason we're here.
            "taxi-direction": rankDir === "LR" ? "horizontal" : "vertical",
            "taxi-turn": 50,
            "taxi-turn-min-distance": 12,
            "target-arrow-shape": "none",
            "source-endpoint": "outside-to-line",
            "target-endpoint": "outside-to-line",
            opacity: 0.85,
          },
        },
        {
          selector: "node:selected",
          style: {
            "border-color": "#cc785c",
            "border-width": 2,
            "overlay-color": "#cc785c",
            "overlay-opacity": 0,
          },
        },
        {
          selector: "edge.dimmed",
          style: { opacity: 0.14 },
        },
        {
          selector: "edge.lit",
          style: {
            "line-color": "#cc785c",
            opacity: 1,
            width: 2,
          },
        },
        {
          selector: "node.dimmed",
          style: { opacity: 0.3 },
        },
      ],
      wheelSensitivity: 0.2,
      minZoom: 0.4,
      maxZoom: 2.5,
      autoungrabify: true,
    });

    // Lineage highlight on hover (built-in primitive — one line per dir).
    cy.on("mouseover", "node", (evt) => {
      const focal = evt.target;
      const hood = focal.predecessors().union(focal).union(focal.successors());
      cy.elements().not(hood).addClass("dimmed");
      hood.edges().addClass("lit");
    });
    cy.on("mouseout", "node", () => {
      cy.elements().removeClass("dimmed");
      cy.elements().removeClass("lit");
    });

    cyRef.current = cy;
    return () => {
      cy.destroy();
      cyRef.current = null;
    };
  }, [elements, rankDir]);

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
      <DemoHeader title="cytoscape.js · fp-lfq-mbr">
        <label style={{ fontSize: 11, color: TEXT_MUTED }}>direction:</label>
        <select
          value={rankDir}
          onChange={(e) => setRankDir(e.target.value as "LR" | "TB")}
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
