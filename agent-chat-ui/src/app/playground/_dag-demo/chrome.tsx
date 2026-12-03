"use client";

// Shared header/footer chrome for the DAG demo pages.

import React from "react";
import { DEMO_META, NODE_BG, NODE_BORDER, TEXT_INK, TEXT_MUTED } from "./shared";

export function DemoHeader({
  title,
  children,
}: {
  title: string;
  children?: React.ReactNode;
}) {
  return (
    <div
      style={{
        padding: "10px 16px",
        borderBottom: `1px solid ${NODE_BORDER}`,
        background: NODE_BG,
        display: "flex",
        alignItems: "center",
        gap: 12,
        fontSize: 13,
        color: TEXT_INK,
      }}
    >
      <a
        href="/playground/dag-comparison"
        style={{ color: TEXT_MUTED, textDecoration: "none", fontSize: 11 }}
      >
        ← all demos
      </a>
      <strong style={{ fontFamily: "Georgia, serif", fontSize: 15 }}>
        {title}
      </strong>
      <span style={{ color: TEXT_MUTED, fontSize: 11 }}>
        {DEMO_META.topologyDesc}
      </span>
      <div style={{ flex: 1 }} />
      {children}
    </div>
  );
}

export function DemoFooter() {
  return (
    <div
      style={{
        padding: "8px 16px",
        borderTop: `1px solid ${NODE_BORDER}`,
        background: NODE_BG,
        fontSize: 11,
        color: TEXT_MUTED,
        lineHeight: 1.6,
      }}
    >
      <strong style={{ color: TEXT_INK }}>What to look for:</strong>{" "}
      {DEMO_META.hint}
    </div>
  );
}
