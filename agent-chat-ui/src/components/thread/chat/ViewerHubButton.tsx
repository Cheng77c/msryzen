"use client";

import { Layers } from "lucide-react";
import React, { useEffect, useState } from "react";

import { Button } from "@/components/ui/button";
import { useT } from "@/i18n";
import { resolveBrowserApiBase } from "@/lib/backend-url";

export type ViewerHubInfo = {
  available: boolean;
  base_url?: string;
  datasets_url?: string;
  agent_cases_url?: string;
  agent_import_enabled?: boolean;
  recipe_count?: number;
  reason?: string;
};

export function isSafeHttpUrl(raw: unknown): raw is string {
  if (typeof raw !== "string" || !raw.trim()) return false;
  try {
    const parsed = new URL(raw, window.location.origin);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}

export function ViewerHubButton() {
  const t = useT();
  const [hub, setHub] = useState<ViewerHubInfo | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const base = resolveBrowserApiBase() || "/api";
    void Promise.resolve()
      .then(() =>
        fetch(`${base}/visualize/hub`, {
          cache: "no-store",
          signal: controller.signal,
        }),
      )
      .then(async (res) => {
        if (!res || !res.ok) return null;
        return (await res.json()) as unknown;
      })
      .then((raw) => {
        if (controller.signal.aborted) return;
        if (
          raw &&
          typeof raw === "object" &&
          typeof (raw as ViewerHubInfo).available === "boolean"
        ) {
          setHub(raw as ViewerHubInfo);
        } else {
          setHub(null);
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) setHub(null);
      });
    return () => controller.abort();
  }, []);

  if (!hub) return null;

  if (!hub.available || !isSafeHttpUrl(hub.datasets_url)) {
    return (
      <span title={t("chat.viewerHubOffline")} className="inline-flex">
        <Button
          variant="ghost"
          size="sm"
          disabled
          data-testid="viewer-hub-button"
          aria-label={t("chat.viewerHubOffline")}
          title={t("chat.viewerHubOffline")}
          className="h-8 gap-1.5 px-2 text-xs text-fg-muted opacity-50"
        >
          <Layers className="size-3.5 text-fg-muted" aria-hidden />
          <span className="hidden sm:inline">{t("chat.viewerHub")}</span>
        </Button>
      </span>
    );
  }

  const targetUrl = hub.datasets_url;
  const recipeCount = typeof hub.recipe_count === "number" ? hub.recipe_count : 0;
  const title = hub.agent_import_enabled
    ? t("chat.viewerHubAdaptTitle", { count: recipeCount })
    : t("chat.viewerHubTitle");

  return (
    <Button
      variant="ghost"
      size="sm"
      data-testid="viewer-hub-button"
      aria-label={title}
      title={title}
      onClick={() => {
        window.open(targetUrl, "_blank", "noopener,noreferrer");
      }}
      className="h-8 gap-1.5 px-2 text-xs text-fg-muted hover:text-foreground"
    >
      <Layers className="size-3.5 text-fg-muted" aria-hidden />
      <span className="hidden sm:inline">{t("chat.viewerHub")}</span>
      {hub.agent_import_enabled && (
        <span
          data-testid="viewer-hub-badge"
          className="inline-flex items-center gap-1 rounded-full border border-line px-1.5 py-0.5 text-[10px] leading-none text-fg-muted"
        >
          <span aria-hidden className="size-1.5 rounded-full bg-success" />
          {recipeCount > 0 && <span>{recipeCount}</span>}
        </span>
      )}
    </Button>
  );
}
