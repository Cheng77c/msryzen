"use client";

import { useEffect } from "react";

// Intercept Escape in window capture phase so an inner picker (e.g. FileTreeBrowser)
// closes before Radix Dialog receives the keydown on document.
export function useEscapeClose(active: boolean, onClose: () => void): void {
  useEffect(() => {
    if (!active) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.stopPropagation();
      e.preventDefault();
      onClose();
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [active, onClose]);
}
