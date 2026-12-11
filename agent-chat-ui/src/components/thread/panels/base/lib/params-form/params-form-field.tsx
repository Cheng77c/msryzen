"use client";

// ParamsFormField — renders a single form control matching one JSON Schema
// property kind. Intentionally presentational: validation and value derivation
// live in ParamsForm; this file only owns the input controls and per-field
// chrome (label, action slot, hint row, error row).

import React from "react";

import { useNodeDetailT } from "@/i18n/node-detail";
import type { SchemaFieldDescriptor } from "./schema-loader";

/** A schema default as the form shows it ("trypsin", "20", "on", "a, b"). */
export function formatDefault(v: unknown, on: string, off: string): string {
  if (typeof v === "boolean") return v ? on : off;
  if (Array.isArray(v)) return v.map(String).join(", ");
  if (v === null || v === undefined) return "";
  return typeof v === "object" ? JSON.stringify(v) : String(v);
}

export interface FieldHintRow {
  /** One-sentence rationale produced by the param-suggester subagent. */
  reason: string;
  /** Called when the user clicks ✕ on the hint row. */
  onDismiss: () => void;
}

export interface ParamsFormFieldProps {
  field: SchemaFieldDescriptor;
  value: unknown;
  readonly?: boolean;
  error?: string;
  /** Optional control rendered to the right of the input — typically a ✨
   *  button that triggers per-field LLM suggestion. */
  action?: React.ReactNode;
  /** When non-null, renders a 💡 reason row below the input. */
  hint?: FieldHintRow | null;
  /** The value differs from the schema default (or is set where there is none). */
  modified?: boolean;
  onChange: (newValue: unknown) => void;
}

function isDigit(c: string): boolean {
  return c >= "0" && c <= "9";
}

function parseMaybeNumber(raw: string, integer: boolean): number | string {
  // Allow empty string so users can clear the field mid-edit. Callers treat
  // string values as "still editing" and skip validation until non-empty.
  if (raw.trim() === "") return "";
  const n = integer ? parseInt(raw, 10) : parseFloat(raw);
  if (Number.isNaN(n)) return raw;
  return n;
}

function asStringList(v: unknown): string {
  if (Array.isArray(v)) return v.map((x) => String(x)).join(", ");
  if (typeof v === "string") return v;
  return "";
}

function parseStringList(raw: string): string[] {
  return raw
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
}

export function ParamsFormField({
  field,
  value,
  readonly,
  error,
  action,
  hint,
  modified,
  onChange,
}: ParamsFormFieldProps) {
  const nd = useNodeDetailT();
  const on = nd("nd.params.on");
  const off = nd("nd.params.off");
  const hasDefault = field.default !== undefined && field.default !== null;
  const defaultText = hasDefault ? formatDefault(field.default, on, off) : "";
  const id = `pf-${field.name}`;
  const desc = field.description;
  const disabled = readonly === true;
  const rowClass =
    "pf-row" +
    (error ? " pf-row--error" : "") +
    (hint ? " pf-row--hinted" : "") +
    (modified ? " pf-row--modified" : "");

  let control: React.ReactNode;
  switch (field.kind) {
    case "integer":
    case "number": {
      const integer = field.kind === "integer";
      const raw =
        value === undefined || value === null || value === ""
          ? ""
          : typeof value === "number" || typeof value === "string"
            ? String(value)
            : "";
      control = (
        <input
          id={id}
          type="number"
          step={integer ? 1 : "any"}
          min={field.minimum}
          max={field.maximum}
          inputMode={integer ? "numeric" : "decimal"}
          value={raw}
          placeholder={hasDefault ? defaultText : undefined}
          disabled={disabled}
          onChange={(e) => {
            const txt = e.target.value;
            if (txt === "" || (txt.length === 1 && !isDigit(txt) && txt !== "-")) {
              onChange(txt);
              return;
            }
            onChange(parseMaybeNumber(txt, integer));
          }}
        />
      );
      break;
    }

    case "boolean": {
      const checked = value === true;
      control = (
        <label className="pf-switch">
          <input
            id={id}
            type="checkbox"
            checked={checked}
            disabled={disabled}
            onChange={(e) => onChange(e.target.checked)}
          />
          <span className="pf-switch__label">
            {checked ? on : off}
          </span>
        </label>
      );
      break;
    }

    case "string_enum":
    case "integer_enum": {
      const options = field.enum ?? [];
      const integer = field.kind === "integer_enum";
      const selected = value === undefined || value === null ? "" : String(value);
      control = (
        <select
          id={id}
          value={selected}
          disabled={disabled}
          onChange={(e) => {
            const raw = e.target.value;
            if (raw === "") {
              onChange(undefined);
              return;
            }
            onChange(integer ? parseInt(raw, 10) : raw);
          }}
        >
          <option value="">
            {hasDefault ? nd("nd.params.defaultOption", { value: defaultText }) : nd("nd.params.unset")}
          </option>
          {options.map((opt) => (
            <option key={String(opt)} value={String(opt)}>
              {String(opt)}
            </option>
          ))}
        </select>
      );
      break;
    }

    case "array_of_strings": {
      control = (
        <input
          id={id}
          type="text"
          value={asStringList(value)}
          disabled={disabled}
          placeholder={hasDefault ? defaultText : nd("nd.params.listPlaceholder")}
          onChange={(e) => onChange(parseStringList(e.target.value))}
        />
      );
      break;
    }

    case "string": {
      const raw = value === undefined || value === null ? "" : String(value);
      control = (
        <input
          id={id}
          type="text"
          value={raw}
          placeholder={hasDefault ? defaultText : undefined}
          disabled={disabled}
          onChange={(e) => onChange(e.target.value)}
        />
      );
      break;
    }

    default: {
      const raw =
        value === undefined || value === null
          ? ""
          : typeof value === "string"
            ? value
            : JSON.stringify(value);
      control = (
        <input
          id={id}
          type="text"
          value={raw}
          disabled={disabled}
          onChange={(e) => onChange(e.target.value)}
        />
      );
    }
  }

  return (
    <div className={rowClass} data-field={field.name} data-modified={modified ? "true" : undefined}>
      <label htmlFor={id} className="pf-row__label">
        <span className="pf-row__name">
          {field.name}
          {modified && (
            <span
              className="pf-row__mod"
              title={hasDefault ? nd("nd.params.default", { value: defaultText }) : undefined}
            >
              {nd("nd.params.modified")}
            </span>
          )}
        </span>
        {desc && <span className="pf-row__desc">{desc}</span>}
      </label>
      <div className="pf-row__control">
        {control}
        {action && <span className="pf-row__action">{action}</span>}
      </div>
      {hint && (
        <div className="pf-row__hint" role="note">
          <span className="pf-row__hint-icon" aria-hidden="true">💡</span>
          <span className="pf-row__hint-text">{hint.reason}</span>
          <button
            type="button"
            className="pf-row__hint-dismiss"
            aria-label="Dismiss suggestion"
            onClick={hint.onDismiss}
          >
            ✕
          </button>
        </div>
      )}
      {error && <div className="pf-row__error" role="alert">{error}</div>}
    </div>
  );
}
