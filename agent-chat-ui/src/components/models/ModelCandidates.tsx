"use client";
import { useEffect, useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { useModelsT } from "@/i18n/models";
import {
  fetchRemoteModels,
  ModelsApiError,
  type Candidate,
  type Preset,
  type Protocol,
} from "@/lib/models";
import { CapabilityBadges } from "./CapabilityBadges";

const fromCatalog = (preset: Preset | undefined): Candidate[] =>
  (preset?.models ?? []).map((m) => ({
    id: m.id,
    name: m.name,
    chat: true,
    in_catalog: true,
    tool_call: m.tool_call,
    vision: m.vision,
    reasoning: m.reasoning,
    context_window: m.context,
  }));

// Deduplicate StrictMode double-invocations per request key so backend 409 lock is not triggered.
const inflight = new Map<string, Promise<{ models: Candidate[] }>>();

function fetchOnce(body: {
  protocol: Protocol;
  base_url: string;
  preset?: string;
  api_key?: string;
  api_key_value?: string;
}) {
  const key = `${body.protocol}|${body.base_url}|${body.preset ?? ""}`;
  let pending = inflight.get(key);
  if (!pending) {
    pending = fetchRemoteModels(body).finally(() => inflight.delete(key));
    inflight.set(key, pending);
  }
  return pending;
}

/** Remote model picker dialog with catalog fallback and search filtering. */
export function ModelCandidates({
  protocol,
  presetId,
  preset,
  baseUrl,
  apiKey,
  apiKeyValue,
  onSelect,
  onClose,
}: {
  protocol: Protocol;
  presetId: string;
  preset?: Preset;
  baseUrl: string;
  apiKey: string;
  apiKeyValue?: string;
  onSelect: (candidate: Candidate) => void;
  onClose: () => void;
}) {
  const t = useModelsT();
  const [items, setItems] = useState<Candidate[] | null>(null);
  const [error, setError] = useState("");
  const [query, setQuery] = useState("");
  const [showAll, setShowAll] = useState(false);

  useEffect(() => {
    let active = true;
    fetchOnce({
      protocol,
      base_url: baseUrl,
      preset: presetId,
      api_key: apiKey,
      ...(apiKeyValue ? { api_key_value: apiKeyValue } : {}),
    })
      .then((res) => active && setItems(res.models))
      .catch((err) => {
        if (!active) return;
        setError(err instanceof ModelsApiError && err.detail ? err.detail : t("failed"));
        setItems(fromCatalog(preset));
      });
    return () => {
      active = false;
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    return (items ?? []).filter(
      (m) => (showAll || m.chat) && (!q || m.id.toLowerCase().includes(q) || m.name.toLowerCase().includes(q)),
    );
  }, [items, query, showAll]);

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="h-[80vh] w-[min(40rem,94vw)] gap-3 p-5">
        <DialogTitle>{t("candidatesTitle")}</DialogTitle>
        <DialogDescription className="sr-only">{t("candidatesTitle")}</DialogDescription>
        <Input
          aria-label={t("search")}
          placeholder={t("search")}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <label className="flex items-center gap-2 text-sm">
          <input type="checkbox" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} />
          {t("showAll")}
        </label>
        {error && (
          <p role="alert" className="text-sm text-[#9a2b2b]">
            {error}
            {preset?.models.length ? ` ${t("candidatesFallback")}` : ""}
          </p>
        )}
        <ul className="min-h-0 flex-1 space-y-1 overflow-y-auto">
          {items === null && <li role="status">{t("fetching")}</li>}
          {visible.map((m) => (
            <li key={m.id}>
              <button
                type="button"
                className="flex w-full items-center gap-2 rounded px-2 py-1.5 text-left hover:bg-background"
                onClick={() => onSelect(m)}
              >
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-sm">{m.name || m.id}</span>
                  <span className="block truncate font-mono text-xs text-fg-subtle">{m.id}</span>
                </span>
                {m.in_catalog && (
                  <span className="rounded border px-1.5 py-0.5 text-[10px]">{t("inCatalog")}</span>
                )}
                <CapabilityBadges caps={m} />
              </button>
            </li>
          ))}
        </ul>
        <div className="flex justify-end">
          <Button variant="outline" onClick={onClose}>
            {t("cancel")}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
