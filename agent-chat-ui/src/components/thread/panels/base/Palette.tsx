// Palette — generic left-rail tool palette driven by plugin.palette.
//
// Renders plugin.palette.tools grouped by family (collapsible). Family
// ordering / labels / accent colors are passed by the host because the
// plugin interface (intentionally) does not carry presentation metadata.
//
// Tool entries are HTML5-draggable; the drop side reads them via
// useFlowDrop (application/x-bu-tool MIME). Double-click — or Enter / Space
// on a focused entry — also dispatches onAddTool so users can stamp without
// a drag. Hovering or focusing an entry shows its summary (and, for a tool
// that cannot run here, why) in one floating card beside the rail; the card
// lives outside the entries so their text stays just the tool's name.
//
// Templates / scenario tabs are not included here — pass them via
// `extraTabs` so panels with template galleries (bottom-up) can plug
// them in without forcing every panel to grow that surface.

"use client";

import React, { useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { ChevronRight } from "lucide-react";
import { useT } from "@/i18n";
import { useWorkbenchPaletteT } from "@/i18n/workbench-palette";
import { familyIcon } from "./lib/familyIcon";
import { useFamilyLabel } from "./lib/useFamilyLabel";
import type { PanelPlugin, ToolSpec } from "./types";

export interface PaletteFamilyTheme {
  label: string;
  color: string;
}

export interface PaletteExtraTab {
  id: string;
  label: string;
  render: () => ReactNode;
}

export interface PaletteProps {
  plugin: PanelPlugin;
  /** Ordered family ids. Tools without a family or whose family is not in
   *  this list are placed in an "Other" bucket at the bottom. */
  familyOrder?: string[];
  familyTheme?: Record<string, PaletteFamilyTheme>;
  onAddTool?: (toolId: string) => void;
  extraTabs?: PaletteExtraTab[];
  searching?: boolean;
}

/** Hover delay before the card shows; focus shows it at once. */
const TIP_DELAY_MS = 350;
const TIP_W = 248;
const TIP_GAP = 8;

type Tip = { tool: ToolSpec; rect: DOMRect };

export function Palette({
  plugin, familyOrder, familyTheme, onAddTool, extraTabs = [], searching = false,
}: PaletteProps) {
  const t = useT();
  const wp = useWorkbenchPaletteT();
  const tabs = [{ id: "tools", label: "tools" }, ...extraTabs];
  const [tabId, setTabId] = useState<string>("tools");
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  const [tip, setTip] = useState<Tip | null>(null);
  const tipTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const tipRef = useRef<HTMLDivElement | null>(null);
  const [tipTop, setTipTop] = useState<number | null>(null);
  const tipId = useId();

  const tools = plugin.palette.tools;
  const order = [...new Set([...(familyOrder ?? []), ...tools.map((t) => t.family ?? "other")])];

  const familyLabel = useFamilyLabel();

  const toggleFamily = (f: string) =>
    setCollapsed((prev) => {
      const next = new Set(prev);
      if (next.has(f)) next.delete(f);
      else next.add(f);
      return next;
    });

  const clearTimer = () => {
    if (tipTimer.current) clearTimeout(tipTimer.current);
    tipTimer.current = null;
  };
  const hideTip = () => {
    clearTimer();
    setTip(null);
  };
  const showTip = (tool: ToolSpec, el: HTMLElement, delay: number) => {
    clearTimer();
    const open = () => setTip({ tool, rect: el.getBoundingClientRect() });
    if (delay > 0) tipTimer.current = setTimeout(open, delay);
    else open();
  };
  useEffect(() => clearTimer, []);
  // A new filter or search can drop the entry under the card without a
  // mouseleave ever firing.
  useEffect(() => {
    if (tipTimer.current) clearTimeout(tipTimer.current);
    tipTimer.current = null;
    setTip(null);
  }, [tools]);

  // Keep the card inside the window: measured once it has rendered.
  useLayoutEffect(() => {
    if (!tip) {
      setTipTop(null);
      return;
    }
    const h = tipRef.current?.offsetHeight ?? 0;
    setTipTop(Math.max(TIP_GAP, Math.min(tip.rect.top, window.innerHeight - h - TIP_GAP)));
  }, [tip]);

  // Beside the rail on whichever side has room; the workbench rail sits on
  // the right, so that is usually the left.
  const tipLeft = tip
    ? tip.rect.left - TIP_W - TIP_GAP >= TIP_GAP
      ? tip.rect.left - TIP_W - TIP_GAP
      : Math.min(tip.rect.right + TIP_GAP, window.innerWidth - TIP_W - TIP_GAP)
    : 0;

  // ↑ / ↓ walk the group heads and entries in order.
  const onListKey = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    const stops = [
      ...e.currentTarget.querySelectorAll<HTMLElement>(
        ".bu-palette__group-toggle, .bu-palette__item",
      ),
    ];
    const at = stops.indexOf(document.activeElement as HTMLElement);
    if (at < 0) return;
    e.preventDefault();
    stops[Math.max(0, Math.min(stops.length - 1, at + (e.key === "ArrowDown" ? 1 : -1)))]?.focus();
  };

  return (
    <div className="bu-palette">
      {tabs.length > 1 && (
        <div className="bu-palette__tabs">
          {tabs.map((t) => (
            <button
              key={t.id}
              onClick={() => setTabId(t.id)}
              className={
                "bu-palette__tab" +
                (tabId === t.id ? " bu-palette__tab--active" : "")
              }
            >
              {t.label}
            </button>
          ))}
        </div>
      )}
      <div className="bu-palette__scroll" onKeyDown={onListKey} onScroll={hideTip}>
        {tabId === "tools"
          ? order.map((family) => {
              const familyTools = tools.filter((t) => (t.family ?? "other") === family);
              if (familyTools.length === 0) return null;
              const isCollapsed = !searching && collapsed.has(family);
              const theme = familyTheme?.[family];
              const name = theme?.label ?? familyLabel(family);
              const Icon = familyIcon(family);
              return (
                <div key={family} className="bu-palette__group">
                  <button
                    type="button"
                    onClick={() => toggleFamily(family)}
                    className="bu-palette__group-toggle"
                    aria-expanded={!isCollapsed}
                    aria-label={wp("wbPal.group", { name, count: familyTools.length })}
                  >
                    <ChevronRight
                      className={"bu-palette__caret" + (isCollapsed ? "" : " bu-palette__caret--open")}
                      size={12}
                      strokeWidth={1.6}
                      aria-hidden
                    />
                    {theme?.color && (
                      <span
                        className="bu-palette__dot"
                        style={{ background: theme.color }}
                      />
                    )}
                    <span className="bu-palette__group-name">{name}</span>
                    <span className="bu-palette__group-count" aria-hidden>
                      {familyTools.length}
                    </span>
                  </button>
                  {!isCollapsed &&
                    familyTools.map((tool) => (
                      <div
                        key={tool.id}
                        role="button"
                        tabIndex={0}
                        draggable
                        data-tool-id={tool.id}
                        aria-describedby={tip?.tool.id === tool.id ? tipId : undefined}
                        onDragStart={(e) => {
                          e.dataTransfer.setData("application/x-bu-tool", tool.id);
                          e.dataTransfer.effectAllowed = "copy";
                          hideTip();
                          // After the browser has taken its drag image, so the
                          // ghost is the entry itself and the source dims.
                          const el = e.currentTarget;
                          requestAnimationFrame(() => el.classList.add("bu-palette__item--dragging"));
                        }}
                        onDragEnd={(e) => e.currentTarget.classList.remove("bu-palette__item--dragging")}
                        onDoubleClick={() => onAddTool?.(tool.id)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            onAddTool?.(tool.id);
                          } else if (e.key === "Escape") {
                            hideTip();
                          }
                        }}
                        onMouseEnter={(e) => showTip(tool, e.currentTarget, TIP_DELAY_MS)}
                        onMouseLeave={hideTip}
                        onFocus={(e) => showTip(tool, e.currentTarget, 0)}
                        onBlur={hideTip}
                        className={
                          "bu-palette__item" +
                          (tool.unavailableReason ? " bu-palette__item--unavailable" : "")
                        }
                      >
                        <Icon className="bu-palette__icon" size={14} strokeWidth={1.6} aria-hidden />
                        <span className="bu-palette__label">{tool.label}</span>
                        {tool.unavailableReason && (
                          <span className="bu-palette__tag">{wp("wbPal.unavailableTag")}</span>
                        )}
                      </div>
                    ))}
                </div>
              );
            })
          : extraTabs.find((t) => t.id === tabId)?.render()}
      </div>
      {tip &&
        createPortal(
          <div
            ref={tipRef}
            id={tipId}
            role="tooltip"
            data-testid="palette-tip"
            className="bu-palette__tip"
            style={{
              left: tipLeft,
              top: tipTop ?? tip.rect.top,
              width: TIP_W,
              visibility: tipTop === null ? "hidden" : undefined,
            }}
          >
            <div className="bu-palette__tip-name">{tip.tool.label}</div>
            {tip.tool.description && (
              <div className="bu-palette__tip-desc">{tip.tool.description}</div>
            )}
            {tip.tool.unavailableReason && (
              <div className="bu-palette__tip-warn">
                {t("palette.unavailable", { reason: tip.tool.unavailableReason })}
              </div>
            )}
            <div className="bu-palette__tip-hint">{wp("wbPal.itemHint")}</div>
          </div>,
          document.body,
        )}
    </div>
  );
}
