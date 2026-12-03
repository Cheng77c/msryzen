// BasePanel — real 3-column DAG-panel shell (Phase 2, Option A minimal).
//
// Phase 1 status: this file was a placeholder. Phase 2 wires it up as the
// generic chrome the bottom-up panel renders inside; the top-down panel
// keeps its bespoke header+tabs+floating-inspector layout (which does not
// fit a 3-column grid) and only depends on BasePanelProvider for the
// ReactFlowProvider wrap.
//
// What BasePanel renders, in order, when used as a 3-col host:
//
//   <ReactFlowProvider>
//     <div column>
//       {header}                       ← caller-supplied toolbar
//       <div 3-col flex>
//         <Palette plugin={...} />     ← reads plugin.palette.tools
//         <main onDrop={dropHandler}>  ← uses plugin.acceptedTools
//           {canvas(handlers)}         ← render-prop with onDragOver/onDrop
//         </main>
//         <aside inspector>            ← reads plugin.inspectorTabs (tabs)
//           {inspector(activeTabId)}   ← caller renders tab body
//         </aside>
//       </div>
//       {children}                     ← dialogs / overlays
//     </div>
//   </ReactFlowProvider>
//
// The PanelPlugin interface (see ./types) is the only contract callers
// extend through. acceptedTools/palette/inspectorTabs are consulted at
// the locations marked above; nothing else on plugin is read here.

"use client";

import React, { useEffect, useRef, useState, type ReactNode, type DragEvent } from "react";
import { ReactFlowProvider } from "@xyflow/react";
import { PanelLeftClose, PanelLeftOpen, PanelRightClose, PanelRightOpen } from "lucide-react";
import { Palette } from "./Palette";
import { useFlowDrop, type DroppedItem } from "./lib/useFlowDrop";
import type { PanelPlugin } from "./types";
import "./base-panel.css";

export type {
  PanelPlugin,
  ToolSpec,
  TemplateSpec,
  PaletteConfig,
  PaletteGroupBy,
  NodeRenderer,
  InspectorTabConfig,
} from "./types";


/** Overlay drawer sizing: the least it may be, the strip of canvas always
 *  left above it, and one keyboard step of its handle (px). */
const INSPECTOR_MIN_H = 200;
const INSPECTOR_KEEP = 56;
const INSPECTOR_STEP = 24;

export interface BasePanelCanvasHandlers {
  onDragOver: (e: DragEvent) => void;
  onDrop: (e: DragEvent) => void;
}

export interface BasePanelProps {
  plugin: PanelPlugin;
  /** Extra class appended to the outer .bu-shell (e.g. fullscreen). */
  className?: string;
  /** Toolbar row above the 3-column body. */
  header?: ReactNode;
  /** Optional palette override (e.g. when the panel needs custom tabs like
   *  templates). When omitted, the generic Palette renders plugin.palette. */
  palette?: ReactNode;
  /** Which side the palette rail sits on. Default "left". */
  palettePosition?: "left" | "right";
  /** Controlled collapse state for the palette rail. When omitted, BasePanel
   *  manages its own internal state. */
  paletteCollapsed?: boolean;
  onPaletteCollapsedChange?: (collapsed: boolean) => void;
  /** Canvas render-prop — receives drop handlers wired to plugin.acceptedTools. */
  canvas: (handlers: BasePanelCanvasHandlers) => ReactNode;
  /** Active inspector tab id (controlled). When null the right rail is hidden. */
  activeTabId?: string | null;
  onActiveTabChange?: (id: string) => void;
  /** Inspector body render-prop. Receives the currently selected tab id so
   *  callers with non-TreeNode selection models can render their own body
   *  while BasePanel still owns the tab strip from plugin.inspectorTabs. */
  inspector?: (activeTabId: string) => ReactNode;
  /** Draw the inspector over the canvas's right edge instead of beside it, so
   *  opening it does not narrow (and re-flow) the canvas. */
  inspectorOverlay?: boolean;
  /** Rendered above the inspector's tab strip (the selection's title and
   *  actions). */
  inspectorHead?: ReactNode;
  /** Accessible name of the inspector's tab strip. */
  inspectorTabsLabel?: string;
  /** Overlay drawer only: its height in px. The CSS keeps a strip of canvas
   *  above it however tall this is. */
  inspectorHeight?: number;
  /** Overlay drawer only: fill the whole canvas box. */
  inspectorMaximized?: boolean;
  /** Overlay drawer only: given, the drawer gets a drag handle on its top
   *  edge (also ↑/↓ from the keyboard) that reports the height asked for. */
  onInspectorResize?: (height: number) => void;
  /** Accessible name of that handle. */
  inspectorResizeLabel?: string;
  /** The drawer's rendered height, whenever it changes — what the canvas
   *  actually has to keep the graph clear of. */
  onInspectorMeasure?: (height: number) => void;
  /** Called when an item is dropped onto the canvas after acceptedTools
   *  validation. Caller handles tool/template insertion. */
  onCanvasDrop?: (item: DroppedItem) => void;
  /** Dialogs / overlays rendered as siblings to the 3-col body. */
  children?: ReactNode;
}

function BasePanelBody({
  plugin, className, header, palette,
  palettePosition = "left",
  paletteCollapsed: paletteCollapsedProp,
  onPaletteCollapsedChange,
  canvas, activeTabId, onActiveTabChange,
  inspector, inspectorOverlay, inspectorHead, inspectorTabsLabel,
  inspectorHeight, inspectorMaximized, onInspectorResize, inspectorResizeLabel,
  onInspectorMeasure, onCanvasDrop, children,
}: BasePanelProps) {
  const handlers = useFlowDrop(plugin.acceptedTools, onCanvasDrop);
  const tabs = plugin.inspectorTabs;
  const showInspector = inspector != null && activeTabId != null && tabs.length > 0;

  const [internalCollapsed, setInternalCollapsed] = useState(false);
  const collapsed = paletteCollapsedProp ?? internalCollapsed;
  const toggleCollapsed = () => {
    const next = !collapsed;
    if (onPaletteCollapsedChange) onPaletteCollapsedChange(next);
    else setInternalCollapsed(next);
  };

  const paletteNode = palette ?? <Palette plugin={plugin} />;
  const isRight = palettePosition === "right";

  const ToggleIcon = collapsed
    ? (isRight ? PanelRightOpen : PanelLeftOpen)
    : (isRight ? PanelRightClose : PanelLeftClose);

  const paletteRail = (
    <aside
      className={
        "bu-palette-rail" +
        (collapsed ? " bu-palette-rail--collapsed" : "") +
        (isRight ? " bu-palette-rail--right" : " bu-palette-rail--left")
      }
    >
      <div className="bu-palette-rail__head">
        <button
          type="button"
          className="bu-palette-rail__toggle"
          onClick={toggleCollapsed}
          title={collapsed ? "Expand tools" : "Collapse tools"}
          aria-label={collapsed ? "Expand tools panel" : "Collapse tools panel"}
        >
          <ToggleIcon className="size-4" />
        </button>
      </div>
      {!collapsed && <div className="bu-palette-rail__body">{paletteNode}</div>}
    </aside>
  );

  // The strip is a tablist: arrow keys move between tabs (wrapping), Home and
  // End jump to the ends, and only the active tab sits in the Tab order.
  const onTabKey = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const keys = ["ArrowLeft", "ArrowRight", "Home", "End"];
    if (!keys.includes(e.key) || tabs.length === 0) return;
    e.preventDefault();
    const at = Math.max(0, tabs.findIndex((t) => t.id === activeTabId));
    const next =
      e.key === "Home" ? 0
        : e.key === "End" ? tabs.length - 1
          : (at + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
    onActiveTabChange?.(tabs[next].id);
    e.currentTarget
      .querySelectorAll<HTMLButtonElement>('[role="tab"]')[next]?.focus();
  };

  // ── Drawer height ──────────────────────────────────────────────────────
  const asideRef = useRef<HTMLElement | null>(null);
  useEffect(() => {
    const el = asideRef.current;
    if (!showInspector || !el || !onInspectorMeasure) return;
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => onInspectorMeasure(el.getBoundingClientRect().height));
    ro.observe(el);
    return () => ro.disconnect();
  }, [showInspector, onInspectorMeasure]);
  /** The tallest the drawer may be: its canvas box less the strip kept above. */
  const maxHeight = () => {
    const box = asideRef.current?.parentElement?.getBoundingClientRect().height ?? 0;
    return box > 0 ? Math.max(INSPECTOR_MIN_H, box - INSPECTOR_KEEP) : Number.POSITIVE_INFINITY;
  };
  const clampHeight = (h: number) => Math.round(Math.min(maxHeight(), Math.max(INSPECTOR_MIN_H, h)));
  const onResizeStart = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!onInspectorResize || e.button !== 0) return;
    e.preventDefault();
    const startY = e.clientY;
    const startH = asideRef.current?.getBoundingClientRect().height ?? inspectorHeight ?? 0;
    const move = (ev: PointerEvent) => onInspectorResize(clampHeight(startH + startY - ev.clientY));
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };
  const onResizeKey = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (!onInspectorResize || (e.key !== "ArrowUp" && e.key !== "ArrowDown")) return;
    e.preventDefault();
    const h = inspectorHeight ?? asideRef.current?.getBoundingClientRect().height ?? 0;
    onInspectorResize(clampHeight(h + (e.key === "ArrowUp" ? 1 : -1) * INSPECTOR_STEP));
  };

  const inspectorNode = showInspector && (
    <aside
      ref={asideRef}
      className={
        "bu-inspector" +
        (inspectorOverlay ? " bu-inspector--overlay" : "") +
        (inspectorOverlay && inspectorMaximized ? " bu-inspector--max" : "")
      }
      style={
        inspectorOverlay && !inspectorMaximized && inspectorHeight
          ? { height: inspectorHeight }
          : undefined
      }
    >
      {inspectorOverlay && onInspectorResize && !inspectorMaximized && (
        <div
          className="bu-inspector__resize"
          role="separator"
          aria-orientation="horizontal"
          aria-label={inspectorResizeLabel}
          aria-valuenow={inspectorHeight}
          aria-valuemin={INSPECTOR_MIN_H}
          tabIndex={0}
          data-testid="inspector-resize"
          onPointerDown={onResizeStart}
          onKeyDown={onResizeKey}
        />
      )}
      {inspectorHead}
      <div
        className="bu-inspector__tabs"
        role="tablist"
        aria-label={inspectorTabsLabel}
        onKeyDown={onTabKey}
      >
        {tabs.map((t) => {
          const active = activeTabId === t.id;
          return (
            <button
              key={t.id}
              type="button"
              role="tab"
              id={`bu-insp-tab-${t.id}`}
              aria-selected={active}
              aria-controls="bu-insp-panel"
              tabIndex={active ? 0 : -1}
              onClick={() => onActiveTabChange?.(t.id)}
              className={
                "bu-inspector__tab" +
                (active ? " bu-inspector__tab--active" : "")
              }
            >
              {t.label}
            </button>
          );
        })}
      </div>
      <div
        className="bu-inspector__body"
        role="tabpanel"
        id="bu-insp-panel"
        aria-labelledby={`bu-insp-tab-${activeTabId}`}
      >
        {inspector!(activeTabId!)}
      </div>
    </aside>
  );

  return (
    <div className={"bu-shell" + (className ? ` ${className}` : "")}>
      {header}
      <div className={"bu-body" + (inspectorOverlay ? " bu-body--overlay" : "")}>
        {!isRight && paletteRail}
        <div className="bu-canvas">
          {canvas(handlers)}
          {/* An overlay drawer is positioned against the canvas box, not the
              whole body, so a right-hand palette rail is never covered. */}
          {inspectorOverlay && inspectorNode}
        </div>
        {!inspectorOverlay && inspectorNode}
        {isRight && paletteRail}
      </div>
      {children}
    </div>
  );
}

export function BasePanel(props: BasePanelProps) {
  return (
    <ReactFlowProvider>
      <BasePanelBody {...props} />
    </ReactFlowProvider>
  );
}
