"use client";

// Index page for the four DAG-framework spikes. Open each in turn,
// compare the same fp-lfq-mbr topology, decide which to migrate BU to.

import React from "react";

import {
  CANVAS_BG,
  NODE_BG,
  NODE_BORDER,
  TEXT_INK,
  TEXT_MUTED,
  DEMO_META,
} from "../_dag-demo/shared";

interface DemoRow {
  href: string;
  name: string;
  oneLiner: string;
  pros: string[];
  cons: string[];
  bundle: string;
}

const DEMOS: DemoRow[] = [
  {
    href: "/playground/rf-elk-demo",
    name: "React Flow + elkjs",
    oneLiner: "Keep React Flow as renderer; ELK only as layout brain.",
    pros: [
      "Zero framework migration — all React Flow concepts keep working",
      "TD and BU stay on the same engine",
      "Edge routing parity with reaflow (both use ELK ORTHOGONAL)",
    ],
    cons: [
      "~80 lines of glue to maintain (custom edge component reading ELK waypoints)",
      "Layout is async — first paint shows nothing until ELK resolves (~10ms)",
      "No built-in lineage / neighborhood primitive; you wire it yourself",
    ],
    bundle: "+ ELK ~400 KB on top of React Flow",
  },
  {
    href: "/playground/cytoscape-demo",
    name: "Cytoscape.js + dagre",
    oneLiner: "Battle-tested network/graph viz from biology/network analysis.",
    pros: [
      "Many layouts out of the box (dagre, cose-bilkent, fcose, klay, …)",
      "Lineage highlight = one `cy.elements().neighborhood(node)` call",
      "`taxi` edge style gives orthogonal channel routing without ELK",
    ],
    cons: [
      "Render-agnostic of React (useRef + imperative API)",
      "Custom HTML nodes are awkward; we lose the warm-parchment card look",
      "Stylesheet API is its own DSL (CSS-like but not CSS)",
    ],
    bundle: "~400 KB + cytoscape-dagre ~30 KB",
  },
  {
    href: "/playground/g6-demo",
    name: "AntV G6 5.x",
    oneLiner: "Alibaba's comprehensive graph framework; DAG is first-class.",
    pros: [
      "DAG layout + polyline edge routing built in",
      "HTML node type lets us keep the warm-parchment card",
      "Excellent Chinese-language documentation",
    ],
    cons: [
      "Largest bundle (~600 KB minified)",
      "Imperative API; React integration is via vanilla DOM mount",
      "G6 5.x API is newer than 4.x docs floating around online",
    ],
    bundle: "~600 KB",
  },
];

export default function DagComparisonPage() {
  return (
    <div
      style={{
        minHeight: "100vh",
        background: CANVAS_BG,
        padding: "48px 24px",
        fontFamily: "Inter, ui-sans-serif, system-ui, sans-serif",
        color: TEXT_INK,
      }}
    >
      <div style={{ maxWidth: 960, margin: "0 auto" }}>
        <h1
          style={{
            fontFamily: 'Georgia, "Times New Roman", serif',
            fontSize: 32,
            fontWeight: 500,
            letterSpacing: "-0.02em",
            marginBottom: 6,
          }}
        >
          DAG framework comparison
        </h1>
        <p style={{ fontSize: 13, color: TEXT_MUTED, marginBottom: 32 }}>
          Same topology in four frameworks. {DEMO_META.topologyDesc}
        </p>

        <div
          style={{
            background: NODE_BG,
            border: `1px solid ${NODE_BORDER}`,
            borderRadius: 12,
            padding: 18,
            marginBottom: 28,
            fontSize: 12.5,
            color: TEXT_MUTED,
            lineHeight: 1.7,
          }}
        >
          <strong style={{ color: TEXT_INK }}>What to look for in each demo:</strong>
          <br />
          {DEMO_META.hint}
        </div>

        <div style={{ display: "grid", gap: 18 }}>
          {DEMOS.map((d) => (
            <a
              key={d.href}
              href={d.href}
              style={{
                display: "block",
                background: NODE_BG,
                border: `1px solid ${NODE_BORDER}`,
                borderRadius: 12,
                padding: 24,
                textDecoration: "none",
                color: TEXT_INK,
                boxShadow:
                  "0 1px 2px rgba(20,20,19,0.04), 0 1px 1px rgba(20,20,19,0.03)",
                transition: "border-color 150ms ease, box-shadow 150ms ease",
              }}
              onMouseEnter={(e) => {
                e.currentTarget.style.borderColor = "#cc785c";
                e.currentTarget.style.boxShadow =
                  "0 4px 8px -2px rgba(20,20,19,0.06), 0 2px 4px -2px rgba(20,20,19,0.04)";
              }}
              onMouseLeave={(e) => {
                e.currentTarget.style.borderColor = NODE_BORDER;
                e.currentTarget.style.boxShadow =
                  "0 1px 2px rgba(20,20,19,0.04), 0 1px 1px rgba(20,20,19,0.03)";
              }}
            >
              <div
                style={{
                  display: "flex",
                  alignItems: "baseline",
                  gap: 12,
                  marginBottom: 6,
                }}
              >
                <h2
                  style={{
                    fontFamily: 'Georgia, "Times New Roman", serif',
                    fontSize: 22,
                    fontWeight: 500,
                    letterSpacing: "-0.01em",
                    margin: 0,
                  }}
                >
                  {d.name}
                </h2>
                <span
                  style={{
                    fontFamily:
                      'ui-monospace, "JetBrains Mono", monospace',
                    fontSize: 11,
                    color: TEXT_MUTED,
                    background: "#efe9de",
                    padding: "2px 8px",
                    borderRadius: 4,
                  }}
                >
                  {d.bundle}
                </span>
              </div>
              <p
                style={{
                  fontSize: 13.5,
                  color: TEXT_MUTED,
                  marginBottom: 14,
                  marginTop: 0,
                }}
              >
                {d.oneLiner}
              </p>
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "1fr 1fr",
                  gap: 18,
                  fontSize: 12,
                  lineHeight: 1.6,
                }}
              >
                <div>
                  <div
                    style={{
                      fontSize: 10,
                      fontWeight: 600,
                      textTransform: "uppercase",
                      letterSpacing: "0.08em",
                      color: "#4a6b4f",
                      marginBottom: 6,
                    }}
                  >
                    Pros
                  </div>
                  <ul style={{ paddingLeft: 18, margin: 0, color: TEXT_INK }}>
                    {d.pros.map((p, i) => (
                      <li key={i}>{p}</li>
                    ))}
                  </ul>
                </div>
                <div>
                  <div
                    style={{
                      fontSize: 10,
                      fontWeight: 600,
                      textTransform: "uppercase",
                      letterSpacing: "0.08em",
                      color: "#922929",
                      marginBottom: 6,
                    }}
                  >
                    Cons
                  </div>
                  <ul style={{ paddingLeft: 18, margin: 0, color: TEXT_INK }}>
                    {d.cons.map((c, i) => (
                      <li key={i}>{c}</li>
                    ))}
                  </ul>
                </div>
              </div>
            </a>
          ))}
        </div>

        <div
          style={{
            marginTop: 36,
            padding: 18,
            background: NODE_BG,
            border: `1px solid ${NODE_BORDER}`,
            borderRadius: 12,
            fontSize: 12.5,
            lineHeight: 1.7,
            color: TEXT_MUTED,
          }}
        >
          <strong style={{ color: TEXT_INK }}>How to decide:</strong>
          <br />
          1. Open all four side by side. Same topology, same palette — only the
          rendering differs.
          <br />
          2. Look at the three long skip-edges (convert→quant, convert→to_pepxml,
          database→report). Do they route around the middle, or punch through it?
          <br />
          3. Resize the window — does the layout reflow nicely?
          <br />
          4. Toggle direction (RIGHT vs DOWN / LR vs TB) — any framework
          struggling?
          <br />
          5. Then decide. My default vote: reaflow if you want zero glue;
          React Flow + ELK if you want to keep the React Flow ecosystem.
        </div>
      </div>
    </div>
  );
}
