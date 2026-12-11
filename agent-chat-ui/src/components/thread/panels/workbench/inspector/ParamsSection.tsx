// ParamsSection — the selected step's parameters.
//
// Parameter schemas come solely from the backend tool registry (`GET /api/tools/{name}`).
// If fetching the schema fails, the section renders an explicit error state with a
// retry action rather than falling back to any static copy.
//
// A tool the registry reports as unavailable or disabled is shown read-only with the reason.
"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { Search } from "lucide-react";

import { useT } from "@/i18n";
import { useNodeDetailT } from "@/i18n/node-detail";
import {
  checkToolPassthrough,
  fetchToolDetail,
  schemaCache,
  schemaErrorCache,
} from "@/lib/tool-registry/registry";
import { ParamsForm } from "../../base/lib/params-form/params-form";
import { editedKeysOf } from "../lib/editedKeys";
import { getToolSchema } from "../../base/lib/params-form/schema-loader";

/** A search box once a tool has more fields than fit at a glance. */
const SEARCH_FROM = 6;

type ParamsSectionProps = {
  /** Re-keys the form, so selecting another step of the same tool shows that
   *  step's values instead of the previous one's. */
  stepId: string;
  tool: string;
  params: Record<string, unknown>;
  threadId: string | null;
  /** Why the registry says this tool cannot run here, when it says so. */
  unavailableReason?: string | null;
  /** The tool was switched off in settings. */
  disabledInSettings?: boolean;
  /** `editedKeys`: the keys whose value this change set, added or removed. */
  onChange: (params: Record<string, unknown>, editedKeys: string[]) => void;
};

const useToolDetailSchema = (tool: string, threadId: string | null) => {
  const [, setFetched] = useState(0);
  const [retryNonce, setRetryNonce] = useState(0);
  const [loading, setLoading] = useState(() => Boolean(tool && !schemaCache.has(tool)));
  const [loadError, setLoadError] = useState<string | null>(() =>
    tool && !schemaCache.has(tool) ? (schemaErrorCache.get(tool) ?? null) : null,
  );

  useEffect(() => {
    if (!tool) return;
    if (schemaCache.has(tool)) {
      setLoading(false);
      setLoadError(null);
      setFetched((n) => n + 1);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setLoadError(null);
    void fetchToolDetail(tool, threadId)
      .then((detail) => {
        if (cancelled) return;
        schemaErrorCache.delete(tool);
        schemaCache.set(tool, detail);
        setLoading(false);
        setFetched((n) => n + 1);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        const msg = err instanceof Error ? err.message : String(err);
        schemaErrorCache.set(tool, msg);
        setLoadError(msg);
        setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [tool, threadId, retryNonce]);

  const retry = useCallback(() => {
    schemaCache.delete(tool);
    schemaErrorCache.delete(tool);
    setRetryNonce((n) => n + 1);
  }, [tool]);

  return { schema: getToolSchema(tool), loading, loadError, retry };
};

export function ParamsSection({
  stepId,
  tool,
  params,
  threadId,
  unavailableReason,
  disabledInSettings,
  onChange,
}: ParamsSectionProps) {
  const t = useT();
  const nd = useNodeDetailT();
  const { schema, loading, loadError, retry } = useToolDetailSchema(tool, threadId);
  const [passthroughErrors, setPassthroughErrors] = useState<Record<string, string>>({});
  const [query, setQuery] = useState("");
  const checkSeqRef = useRef<Record<string, number>>({});
  const stepSeqRef = useRef(0);

  useEffect(() => {
    stepSeqRef.current += 1;
    for (const key of Object.keys(checkSeqRef.current)) {
      checkSeqRef.current[key] += 1;
    }
    setQuery("");
    setPassthroughErrors({});
  }, [stepId, tool]);

  const hatchParams = useMemo(
    () => new Set((schema?.escapeHatches ?? []).map((h) => h.param)),
    [schema],
  );

  const runPassthroughCheck = useCallback(
    (param: string, rawValue: unknown) => {
      const value = typeof rawValue === "string" ? rawValue : "";
      const seq = (checkSeqRef.current[param] ?? 0) + 1;
      checkSeqRef.current[param] = seq;
      const stepSeq = stepSeqRef.current;
      if (!value.trim()) {
        setPassthroughErrors((prev) => {
          if (!(param in prev)) return prev;
          const next = { ...prev };
          delete next[param];
          return next;
        });
        return;
      }
      void checkToolPassthrough(tool, param, value, threadId)
        .then((res) => {
          if (!res || stepSeq !== stepSeqRef.current || seq !== checkSeqRef.current[param]) {
            return;
          }
          setPassthroughErrors((prev) => {
            if (res.errors.length === 0) {
              if (!(param in prev)) return prev;
              const next = { ...prev };
              delete next[param];
              return next;
            }
            return { ...prev, [param]: res.errors.map((e) => e.message).join("；") };
          });
        })
        .catch(() => {
          /* backend check unavailable; submit preflight remains authoritative */
        });
    },
    [tool, threadId],
  );

  // ParamsForm reports its values on mount as well as on edit; adopting that
  // first report would rewrite the step for merely looking at it.
  const handleChange = useCallback(
    (next: Record<string, unknown>) => {
      const editedKeys = editedKeysOf(params, next);
      if (editedKeys.length === 0) return;
      for (const key of editedKeys) {
        if (hatchParams.has(key)) runPassthroughCheck(key, next[key]);
      }
      onChange(next, editedKeys);
    },
    [params, onChange, hatchParams, runPassthroughCheck],
  );

  const isEmpty =
    schema !== null && schema.fields.length === 0 && schema.escapeHatches.length === 0;
  const showSearch = schema !== null && schema.fields.length > SEARCH_FROM;

  return (
    <section className="nd-sec" data-testid="params-section">
      {disabledInSettings && (
        <div className="bu-facts__note" data-testid="params-disabled">
          {t("workbench.params.disabledInSettings")}
        </div>
      )}
      {unavailableReason && (
        <div className="bu-facts__note" data-testid="params-unavailable">
          {t("workbench.params.unavailable", { reason: unavailableReason })}
        </div>
      )}
      {showSearch && (
        <label className="nd-search">
          <Search size={13} strokeWidth={1.6} aria-hidden />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={nd("nd.params.search")}
            aria-label={nd("nd.params.search")}
            data-testid="params-search"
            autoComplete="off"
          />
        </label>
      )}
      {isEmpty ? (
        <div className="bu-inspector__empty" data-testid="params-empty">
          {t("workbench.params.none")}
        </div>
      ) : (
        <ParamsForm
          key={stepId}
          tool={tool}
          schema={schema}
          schemaError={loadError}
          schemaLoading={loading}
          onRetrySchema={retry}
          initialParams={params}
          errors={passthroughErrors}
          mode={unavailableReason || disabledInSettings ? "readonly" : "edit"}
          query={query}
          onChange={handleChange}
        />
      )}
    </section>
  );
}
