// What an empty canvas shows instead of a blank dot grid: one line on how to
// start and the two ways to do it from here. Drawn over the canvas; only the
// card takes the pointer, so a tool dragged from the rail still drops through.
"use client";

import React from "react";
import { LayoutTemplate, Plus } from "lucide-react";

import { useWorkbenchCanvasT } from "@/i18n/workbench-canvas";

export function CanvasEmpty({
  onBrowseTemplates,
  onAddTool,
}: {
  onBrowseTemplates: () => void;
  onAddTool: () => void;
}) {
  const ct = useWorkbenchCanvasT();
  return (
    <div className="wb-empty" data-testid="wb-canvas-empty">
      <div className="wb-empty__card">
        <p className="wb-empty__title">{ct("wbCanvas.empty.title")}</p>
        <p className="wb-empty__body">{ct("wbCanvas.empty.body")}</p>
        <div className="wb-empty__actions">
          <button type="button" className="wb-empty__btn wb-empty__btn--primary" onClick={onBrowseTemplates}>
            <LayoutTemplate size={14} strokeWidth={1.6} aria-hidden />
            {ct("wbCanvas.empty.templates")}
          </button>
          <button type="button" className="wb-empty__btn" onClick={onAddTool}>
            <Plus size={14} strokeWidth={1.6} aria-hidden />
            {ct("wbCanvas.empty.addTool")}
          </button>
        </div>
        <p className="wb-empty__hint">{ct("wbCanvas.empty.agentHint")}</p>
      </div>
    </div>
  );
}
