"use client";

// ParamsForm — JSON-Schema-driven form for editing a tool's parameters.
//
// Responsibilities:
// - Load the schema for `tool` from schema-loader
// - Render primary fields first; collapse advanced fields behind a toggle
// - Validate on every change using `validateParams` and expose via onChange
// - Optional LLM-driven parameter suggestion via the param-suggester
//   subagent: when both `nodeId` and `client` are provided, render a
//   whole-form ✨ button at the top and per-field ✨ icons next to each
//   input. Each suggestion lands as a hint row showing the agent's reason;
//   editing the field clears the hint so it never disagrees with the
//   actual value.
// - Server-provided `errors` (field -> message) render inline below the
//   matching field

import React, { useCallback, useEffect, useMemo, useState } from "react";
import { ChevronRight, Loader2, Sparkles } from "lucide-react";
import { useNodeDetailT } from "@/i18n/node-detail";
import { ParamsFormField } from "./params-form-field";
import {
  getToolSchema,
  type SchemaFieldDescriptor,
  type ToolSchema,
} from "./schema-loader";
import { validateParams, type FieldError } from "../validators";
import type {
  DraftClient,
  SuggestParamsResponse,
} from "../draft-suggest";
import { DraftClientError } from "../draft-suggest";

interface FieldHint {
  reason: string;
}

export interface ParamsFormProps {
  /** Tool id — any name the registry or the bundled schemas know. A tool
   *  neither source has a schema for renders from `schema` and goes
   *  unvalidated. */
  tool: string;
  /** Pre-resolved schema. When omitted, the form asks the schema loader,
   *  which reads the registry first and the bundled copies second. */
  schema?: ToolSchema;
  initialParams: Record<string, unknown>;
  mode: "create" | "edit" | "readonly";
  onChange?: (params: Record<string, unknown>, valid: boolean) => void;
  /** Field-level errors returned from server 400 responses. */
  errors?: Record<string, string>;
  /** Existing-node mode: when provided alongside `client`, suggester
   *  ✨ buttons hit ``POST /nodes/{nodeId}/suggest-params``. */
  nodeId?: string;
  /** Preflight (create-dialog) mode: when provided alongside `client`
   *  and *without* `nodeId`, suggester ✨ buttons hit
   *  ``POST /nodes/{parentNodeId}/preflight-suggest-params`` with the
   *  current `tool`. Use this when the draft hasn't been created yet. */
  parentNodeId?: string;
  /** Slim DraftClient surface — only the suggester methods are used. */
  client?: Pick<DraftClient, "suggestParams" | "preflightSuggestParams">;
  /** Forwarded to the suggester so cross-thread context is available. */
  threadId?: string;
  /** Show only the fields whose name or description contains this
   *  (case-insensitive), advanced ones included, in one flat list. */
  query?: string;
}

/** Whether a value counts as set: not absent, not an emptied input. */
function isSet(v: unknown): boolean {
  return v !== undefined && v !== null && v !== "" && !(Array.isArray(v) && v.length === 0);
}

/** A field's value differs from its schema default — or is set at all where
 *  the schema names no default. */
export function isModified(field: SchemaFieldDescriptor, value: unknown): boolean {
  if (!isSet(value)) return false;
  if (field.default === undefined || field.default === null) return true;
  return JSON.stringify(value) !== JSON.stringify(field.default);
}

type SuggestLoadingState =
  | null
  | { scope: "all" }
  | { scope: "field"; field: string };

function buildErrorMap(errs: FieldError[]): Record<string, string> {
  const map: Record<string, string> = {};
  for (const e of errs) {
    if (!map[e.field]) map[e.field] = e.message;
  }
  return map;
}

function applySuggestion(
  prev: Record<string, unknown>,
  res: SuggestParamsResponse,
  knownFieldNames: Set<string>,
): Record<string, unknown> {
  // Only apply fields that exist in the tool's JSON schema. Defends against
  // a misbehaving subagent surfacing keys we don't know how to render.
  const next = { ...prev };
  for (const f of res.fields) {
    if (knownFieldNames.has(f.name)) next[f.name] = f.value;
  }
  return next;
}

export function ParamsForm({
  tool,
  schema: schemaOverride,
  initialParams,
  mode,
  onChange,
  errors,
  nodeId,
  parentNodeId,
  client,
  threadId,
  query = "",
}: ParamsFormProps) {
  const nd = useNodeDetailT();
  const schema = useMemo(
    () => schemaOverride ?? getToolSchema(tool),
    [schemaOverride, tool],
  );
  const knownFieldNames = useMemo(
    () => new Set(schema.fields.map((f) => f.name)),
    [schema],
  );

  const [params, setParams] = useState<Record<string, unknown>>(() => ({
    ...initialParams,
  }));
  const [showAdvanced, setShowAdvanced] = useState(false);
  // Which fields lead the form as 已修改, judged once from the values the
  // form opened with (it is re-keyed per step): a field must not jump to
  // another group while it is being typed into. Its marker follows the
  // live value.
  const modifiedAtOpen = useMemo<ReadonlySet<string>>(
    () =>
      new Set(
        schema.fields
          .filter((f) => isModified(f, initialParams[f.name]))
          .map((f) => f.name),
      ),
    // Judged per schema (a registry copy can land after the bundled one),
    // never per edit: initialParams is the step's live params.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [schema],
  );
  const [hints, setHints] = useState<Record<string, FieldHint>>({});
  const [overallNote, setOverallNote] = useState<string | null>(null);
  const [suggestLoading, setSuggestLoading] = useState<SuggestLoadingState>(null);
  const [suggestError, setSuggestError] = useState<string | null>(null);

  // Reset internal state when the *tool* changes (create dialog switching
  // between topfd/toppic/etc.). Callers that want to reset via a new
  // `initialParams` identity should re-key the component instead — we
  // intentionally do NOT depend on `initialParams` here because a caller
  // passing a fresh object literal on every render would form an infinite
  // loop with the `onChange` effect below.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => {
    setParams({ ...initialParams });
    setHints({});
    setOverallNote(null);
    setSuggestError(null);
  }, [tool]);

  const validation = useMemo(() => validateParams(tool, params), [tool, params]);

  const fieldErrors = useMemo(() => {
    const local = buildErrorMap(validation.errors);
    if (!errors) return local;
    return { ...local, ...errors };
  }, [validation.errors, errors]);

  useEffect(() => {
    onChange?.(params, validation.valid);
  }, [params, validation.valid, onChange]);

  const readonly = mode === "readonly";
  // Two suggester modes: existing node (edit) or unborn node (create).
  // Edit takes precedence when both are provided.
  const suggesterMode: "node" | "preflight" | null =
    !readonly && client
      ? nodeId
        ? "node"
        : parentNodeId
          ? "preflight"
          : null
      : null;
  const suggesterReady = suggesterMode !== null;

  const clearHint = useCallback((name: string) => {
    setHints((prev) => {
      if (!(name in prev)) return prev;
      const next = { ...prev };
      delete next[name];
      return next;
    });
  }, []);

  const handleFieldChange = useCallback(
    (name: string, value: unknown) => {
      if (readonly) return;
      // User-driven edits invalidate any pending hint for this field —
      // the suggested value no longer reflects what the user has.
      clearHint(name);
      setParams((prev) => {
        if (value === undefined) {
          if (!(name in prev)) return prev;
          const next = { ...prev };
          delete next[name];
          return next;
        }
        return { ...prev, [name]: value };
      });
    },
    [readonly, clearHint],
  );

  const requestSuggestion = useCallback(
    async (scope: "all" | "field", field?: string) => {
      if (!client || !suggesterMode) return;
      setSuggestLoading(scope === "all" ? { scope: "all" } : { scope: "field", field: field! });
      setSuggestError(null);
      try {
        const res =
          suggesterMode === "node"
            ? await client.suggestParams(nodeId!, {
                scope,
                field,
                current_params: params,
                thread_id: threadId,
              })
            : await client.preflightSuggestParams(parentNodeId!, {
                tool,
                scope,
                field,
                current_params: params,
                thread_id: threadId,
              });
        const filtered = res.fields.filter((f) => knownFieldNames.has(f.name));
        setParams((prev) => applySuggestion(prev, { ...res, fields: filtered }, knownFieldNames));
        setHints((prev) => {
          const next = { ...prev };
          for (const f of filtered) next[f.name] = { reason: f.reason };
          return next;
        });
        if (scope === "all") {
          // Surface an explicit empty-state when the model declined to
          // suggest anything; otherwise the spinner just disappears and
          // it looks like the button is broken. If the model did supply
          // an overall_note, prefer that — it usually explains why.
          if (filtered.length === 0 && !res.overall_note) {
            setOverallNote(
              "Agent had no suggestions to make — current values look reasonable.",
            );
          } else {
            setOverallNote(res.overall_note);
          }
        }
      } catch (e) {
        const msg =
          e instanceof DraftClientError
            ? `Suggestion failed (${e.status}): ${e.message}`
            : e instanceof Error
              ? `Suggestion failed: ${e.message}`
              : "Suggestion failed";
        setSuggestError(msg);
      } finally {
        setSuggestLoading(null);
      }
    },
    [suggesterMode, client, nodeId, parentNodeId, tool, params, threadId, knownFieldNames],
  );

  const renderField = (f: SchemaFieldDescriptor) => {
    const fieldLoading =
      suggestLoading?.scope === "field" && suggestLoading.field === f.name;
    const allLoading = suggestLoading?.scope === "all";
    const action = suggesterReady ? (
      <button
        type="button"
        className="pf-suggest-icon"
        aria-label={`Suggest value for ${f.name}`}
        title={`Ask agent to suggest a value for ${f.name}`}
        disabled={!!suggestLoading}
        onClick={() => requestSuggestion("field", f.name)}
      >
        {fieldLoading || allLoading ? (
          <Loader2 className="size-3.5 animate-spin" />
        ) : (
          <Sparkles className="size-3.5" />
        )}
      </button>
    ) : null;

    const hint = hints[f.name];
    return (
      <ParamsFormField
        key={f.name}
        field={f}
        value={params[f.name]}
        readonly={readonly}
        error={fieldErrors[f.name]}
        action={action}
        hint={hint ? { reason: hint.reason, onDismiss: () => clearHint(f.name) } : null}
        modified={isModified(f, params[f.name])}
        onChange={(v) => handleFieldChange(f.name, v)}
      />
    );
  };

  const q = query.trim().toLowerCase();
  const matched = q
    ? schema.fields.filter((f) =>
        `${f.name} ${f.description ?? ""}`.toLowerCase().includes(q),
      )
    : null;
  const modifiedFields = schema.fields.filter((f) => modifiedAtOpen.has(f.name));
  const primaryFields = schema.fields.filter((f) => f.primary && !modifiedAtOpen.has(f.name));
  const advancedFields = schema.fields.filter((f) => !f.primary && !modifiedAtOpen.has(f.name));

  return (
    <div className="pf-form" data-tool={tool}>
      {suggesterReady && (
        <div className="pf-suggest-bar">
          <button
            type="button"
            className="pf-suggest-all"
            disabled={!!suggestLoading}
            onClick={() => requestSuggestion("all")}
          >
            {suggestLoading?.scope === "all" ? (
              <Loader2 className="size-3.5 animate-spin" />
            ) : (
              <Sparkles className="size-3.5" />
            )}
            <span>Suggest all params</span>
          </button>
          {suggestError && (
            <div className="pf-suggest-error" role="alert">
              {suggestError}
              <button
                type="button"
                aria-label="Dismiss error"
                className="pf-suggest-error__dismiss"
                onClick={() => setSuggestError(null)}
              >
                ✕
              </button>
            </div>
          )}
          {overallNote && (
            <div className="pf-overall-note" role="note">
              <span aria-hidden="true">💬</span>
              <span className="pf-overall-note__text">{overallNote}</span>
              <button
                type="button"
                aria-label="Dismiss note"
                className="pf-overall-note__dismiss"
                onClick={() => setOverallNote(null)}
              >
                ✕
              </button>
            </div>
          )}
        </div>
      )}

      {matched ? (
        <div className="pf-section" data-section="search">
          {matched.length === 0 ? (
            <div className="pf-empty" data-testid="params-no-match">{nd("nd.params.noMatch")}</div>
          ) : (
            matched.map(renderField)
          )}
        </div>
      ) : (
        <>
          {modifiedFields.length > 0 && (
            <div className="pf-section pf-section--modified" data-section="modified">
              <div className="pf-section__title">
                {nd("nd.params.modifiedGroup", { count: modifiedFields.length })}
              </div>
              {modifiedFields.map(renderField)}
            </div>
          )}

          <div className="pf-section pf-section--primary" data-section="primary">
            {primaryFields.length === 0 && modifiedFields.length === 0 && (
              <div className="pf-empty">{nd("nd.params.noPrimary")}</div>
            )}
            {primaryFields.map(renderField)}
          </div>

          {advancedFields.length > 0 && (
            <div className="pf-section pf-section--advanced" data-section="advanced">
              <button
                type="button"
                className="pf-advanced-toggle"
                onClick={() => setShowAdvanced((v) => !v)}
                aria-expanded={showAdvanced}
              >
                <ChevronRight
                  size={13}
                  strokeWidth={1.6}
                  aria-hidden
                  className={"pf-advanced-toggle__chev" + (showAdvanced ? " is-open" : "")}
                />
                {nd("nd.params.more", { count: advancedFields.length })}
              </button>
              {showAdvanced && (
                <div className="pf-section__body">
                  {advancedFields.map(renderField)}
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}
