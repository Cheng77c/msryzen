"use client";

import React from "react";
import { ChevronRight, Loader2, Sparkles } from "lucide-react";

import type { NodeDetailT } from "@/i18n/node-detail";
import { registryCache, type ToolEscapeHatch } from "@/lib/tool-registry/registry";
import type { SchemaFieldDescriptor } from "./schema-loader";

export type SuggestLoadingState =
  | null
  | { scope: "all" }
  | { scope: "field"; field: string };

type SchemaErrorStateProps = {
  error?: string | null;
  onRetry?: () => void;
  nd: NodeDetailT;
};

function SchemaErrorState({ error, onRetry, nd }: SchemaErrorStateProps) {
  const message = error
    ? nd("nd.params.loadErrorDetail", { reason: error })
    : nd("nd.params.loadError");
  return (
    <div className="pf-schema-error" role="alert" data-testid="params-schema-error">
      <span>{message}</span>
      {onRetry && (
        <button type="button" className="pf-schema-error__retry" onClick={onRetry}>
          {nd("nd.params.retry")}
        </button>
      )}
    </div>
  );
}

export type MissingSchemaViewProps = {
  tool: string;
  schemaError?: string | null;
  schemaLoading?: boolean;
  onRetrySchema?: () => void;
  nd: NodeDetailT;
};

export function MissingSchemaView({
  tool,
  schemaError,
  schemaLoading,
  onRetrySchema,
  nd,
}: MissingSchemaViewProps) {
  if (schemaError) {
    return (
      <div className="pf-form" data-tool={tool}>
        <SchemaErrorState error={schemaError} onRetry={onRetrySchema} nd={nd} />
      </div>
    );
  }
  if (schemaLoading) {
    return (
      <div className="pf-form" data-tool={tool}>
        <div className="pf-empty" data-testid="params-loading">
          {nd("nd.params.loading")}
        </div>
      </div>
    );
  }
  return (
    <div className="pf-form" data-tool={tool}>
      <SchemaErrorState error={registryCache.error} onRetry={onRetrySchema} nd={nd} />
    </div>
  );
}

export type PassthroughSectionProps = {
  hatches: ToolEscapeHatch[];
  params: Record<string, unknown>;
  fieldErrors: Record<string, string>;
  readonly: boolean;
  nd: NodeDetailT;
  onChange: (name: string, value: string) => void;
};

export function PassthroughSection({
  hatches,
  params,
  fieldErrors,
  readonly,
  nd,
  onChange,
}: PassthroughSectionProps) {
  if (hatches.length === 0) return null;
  const multi = hatches.length > 1;
  return (
    <div className="pf-section pf-section--passthrough" data-section="passthrough">
      {hatches.map((hatch) => {
        const id = `pf-${hatch.param}`;
        const raw = params[hatch.param];
        const value = typeof raw === "string" ? raw : "";
        const error = fieldErrors[hatch.param];
        const label =
          multi && hatch.program
            ? `${nd("nd.params.passthrough.label")} (${hatch.program})`
            : nd("nd.params.passthrough.label");
        return (
          <div
            key={hatch.param}
            className={"pf-row" + (error ? " pf-row--error" : "")}
            data-field={hatch.param}
            data-passthrough="true"
          >
            <label htmlFor={id} className="pf-row__label">
              <span className="pf-row__name">{label}</span>
              <span className="pf-row__desc">{nd("nd.params.passthrough.help")}</span>
            </label>
            <div className="pf-row__control">
              <textarea
                id={id}
                rows={2}
                value={value}
                disabled={readonly}
                onChange={(e) => onChange(hatch.param, e.target.value)}
              />
            </div>
            {error && (
              <div className="pf-row__error" role="alert">
                {error}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

export type SuggestBarProps = {
  suggestLoading: SuggestLoadingState;
  suggestError: string | null;
  overallNote: string | null;
  onSuggestAll: () => void;
  onDismissError: () => void;
  onDismissNote: () => void;
};

export function SuggestBar({
  suggestLoading,
  suggestError,
  overallNote,
  onSuggestAll,
  onDismissError,
  onDismissNote,
}: SuggestBarProps) {
  return (
    <div className="pf-suggest-bar">
      <button
        type="button"
        className="pf-suggest-all"
        disabled={!!suggestLoading}
        onClick={onSuggestAll}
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
            onClick={onDismissError}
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
            onClick={onDismissNote}
          >
            ✕
          </button>
        </div>
      )}
    </div>
  );
}

export type AdvancedFieldsSectionProps = {
  fields: SchemaFieldDescriptor[];
  expanded: boolean;
  onToggle: () => void;
  renderField: (field: SchemaFieldDescriptor) => React.ReactNode;
  nd: NodeDetailT;
};

export function AdvancedFieldsSection({
  fields,
  expanded,
  onToggle,
  renderField,
  nd,
}: AdvancedFieldsSectionProps) {
  if (fields.length === 0) return null;
  return (
    <div className="pf-section pf-section--advanced" data-section="advanced">
      <button
        type="button"
        className="pf-advanced-toggle"
        onClick={onToggle}
        aria-expanded={expanded}
      >
        <ChevronRight
          size={13}
          strokeWidth={1.6}
          aria-hidden
          className={"pf-advanced-toggle__chev" + (expanded ? " is-open" : "")}
        />
        {expanded ? nd("nd.params.showCore") : nd("nd.params.showAll")}
      </button>
      {expanded && <div className="pf-section__body">{fields.map(renderField)}</div>}
    </div>
  );
}
