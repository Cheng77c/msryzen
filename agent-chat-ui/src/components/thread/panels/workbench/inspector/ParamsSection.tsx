// ParamsSection — the selected step's parameters (design §12.1).
//
// The schema comes from the tool registry first. A workspace pack ships no
// frontend code, so the bundled `src/generated/` copy cannot possibly know
// it; the registry prefetches every tool's detail after loading, and this
// asks for one directly when that has not landed yet, rather than rendering
// an empty form for a tool the backend can describe perfectly well.
//
// A tool the registry reports as unavailable is shown read-only with the
// reason: its parameters are still worth reading, but editing them would
// promise a run that cannot start. A tool switched off in settings is shown
// the same way but says so in its own words: that is the user's choice, not
// the environment's, and a tool can be both.
"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";

import { Search } from "lucide-react";

import { useT } from "@/i18n";
import { useNodeDetailT } from "@/i18n/node-detail";
import { fetchToolDetail, schemaCache } from "@/lib/tool-registry/registry";
import { ParamsForm } from "../../base/lib/params-form/params-form";
import { editedKeysOf } from "../lib/editedKeys";
import { getToolSchema } from "../../base/lib/params-form/schema-loader";

/** A search box once a tool has more fields than fit at a glance. */
const SEARCH_FROM = 6;

export function ParamsSection({
  stepId,
  tool,
  params,
  threadId,
  unavailableReason,
  disabledInSettings,
  onChange,
}: {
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
}) {
  const t = useT();
  const nd = useNodeDetailT();
  const [fetched, setFetched] = useState(0);
  const [query, setQuery] = useState("");
  useEffect(() => setQuery(""), [stepId]);

  useEffect(() => {
    if (!tool || schemaCache.has(tool)) return;
    let cancelled = false;
    void fetchToolDetail(tool, threadId)
      .then((detail) => {
        if (cancelled) return;
        schemaCache.set(tool, detail);
        setFetched((n) => n + 1);
      })
      .catch(() => {
        /* offline or unknown tool — the bundled schema, if any, still applies */
      });
    return () => {
      cancelled = true;
    };
  }, [tool, threadId]);

  const schema = useMemo(
    () => getToolSchema(tool),
    // `fetched` bumping is the signal that the registry's copy has landed.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [tool, fetched],
  );

  // ParamsForm reports its values on mount as well as on edit; adopting that
  // first report would rewrite the step for merely looking at it.
  const handleChange = useCallback(
    (next: Record<string, unknown>) => {
      const editedKeys = editedKeysOf(params, next);
      if (editedKeys.length === 0) return;
      onChange(next, editedKeys);
    },
    [params, onChange],
  );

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
      {schema.fields.length > SEARCH_FROM && (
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
      {schema.fields.length === 0 ? (
        <div className="bu-inspector__empty" data-testid="params-empty">
          {t("workbench.params.none")}
        </div>
      ) : (
        <ParamsForm
          key={stepId}
          tool={tool}
          schema={schema}
          initialParams={params}
          mode={unavailableReason || disabledInSettings ? "readonly" : "edit"}
          query={query}
          onChange={handleChange}
        />
      )}
    </section>
  );
}
