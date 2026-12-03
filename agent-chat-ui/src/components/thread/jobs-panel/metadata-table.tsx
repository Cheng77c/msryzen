"use client";

import React, { useState } from "react";
import { Check, Copy } from "lucide-react";

interface MetadataTableProps {
  metadata: Record<string, unknown>;
}

type MetadataRow = {
  label: string;
  value: string;
  fullWidth?: boolean;
  copyable?: boolean;
};

type MetadataSection = {
  title: string | null;
  rows: MetadataRow[];
};

/** Keys rendered as full-width block at the bottom (not in the 2-col grid). */
const FULL_WIDTH_KEYS = new Set(["summary"]);

/** Keys whose values are file paths — shown full-width with a copy button. */
const PATH_KEYS = new Set(["log_file", "output_dir", "log_path", "output_path"]);

/** Threshold above which a scalar value is rendered full-width (wrapped)
 *  instead of in the truncated 2-column grid. Picked so single-line numeric
 *  metrics still pair up nicely while JSON blobs and percentile summaries
 *  get room to breathe. */
const FULL_WIDTH_VALUE_LEN = 48;

function looksStructured(value: string): boolean {
  const t = value.trimStart();
  return t.startsWith("{") || t.startsWith("[");
}

function formatLabel(key: string): string {
  return key.replace(/_/g, " ");
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isPresent(value: unknown): boolean {
  return value !== null && value !== undefined && value !== "";
}

function formatMetadataValue(value: unknown): string {
  if (typeof value === "number") return value.toLocaleString();
  if (typeof value === "boolean") return String(value);
  if (typeof value === "string") return value;
  if (Array.isArray(value)) return value.map((item) => formatMetadataValue(item)).join(", ");
  return JSON.stringify(value);
}

function flattenRows(
  value: Record<string, unknown>,
  prefix = "",
): MetadataRow[] {
  return Object.entries(value).flatMap(([key, nestedValue]) => {
    if (!isPresent(nestedValue)) return [];

    const label = prefix ? `${prefix} / ${formatLabel(key)}` : formatLabel(key);
    if (isPlainObject(nestedValue)) {
      return flattenRows(nestedValue, label);
    }

    const formatted = formatMetadataValue(nestedValue);
    const row: MetadataRow = { label, value: formatted };
    if (formatted.length > FULL_WIDTH_VALUE_LEN || looksStructured(formatted)) {
      row.fullWidth = true;
    }
    return [row];
  });
}

export function buildMetadataSections(metadata: Record<string, unknown>): MetadataSection[] {
  const rootRows: MetadataRow[] = [];
  const trailingRows: MetadataRow[] = [];
  const nestedSections: MetadataSection[] = [];

  for (const [key, value] of Object.entries(metadata)) {
    if (!isPresent(value)) continue;

    if (isPlainObject(value)) {
      const rows = flattenRows(value);
      if (rows.length > 0) {
        nestedSections.push({
          title: key,
          rows,
        });
      }
      continue;
    }

    if (FULL_WIDTH_KEYS.has(key)) {
      trailingRows.push({
        label: formatLabel(key),
        value: formatMetadataValue(value),
        fullWidth: true,
      });
      continue;
    }

    if (PATH_KEYS.has(key)) {
      trailingRows.push({
        label: formatLabel(key),
        value: formatMetadataValue(value),
        fullWidth: true,
        copyable: true,
      });
      continue;
    }

    const formatted = formatMetadataValue(value);
    if (formatted.length > FULL_WIDTH_VALUE_LEN || looksStructured(formatted)) {
      trailingRows.push({
        label: formatLabel(key),
        value: formatted,
        fullWidth: true,
      });
      continue;
    }

    rootRows.push({
      label: formatLabel(key),
      value: formatted,
    });
  }

  // summary-like rows always go last
  if (trailingRows.length > 0) {
    rootRows.push(...trailingRows);
  }

  return [
    ...(rootRows.length > 0 ? [{ title: null, rows: rootRows }] : []),
    ...nestedSections,
  ];
}

export function MetadataTable({ metadata }: MetadataTableProps) {
  const sections = buildMetadataSections(metadata);
  if (sections.length === 0) return null;

  return (
    <div className="space-y-4">
      {sections.map((section) => (
        <div key={section.title ?? "root"} className="space-y-2">
          {section.title && (
            <div className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
              {section.title}
            </div>
          )}
          <div className="grid grid-cols-2 gap-x-4 gap-y-2">
            {section.rows.filter((r) => !r.fullWidth).map((row) => (
              <div key={`${section.title ?? "root"}-${row.label}`} className="flex flex-col min-w-0">
                <span className="text-xs uppercase tracking-wide text-muted-foreground">
                  {row.label}
                </span>
                <span className="text-sm font-mono font-medium truncate" title={row.value}>
                  {row.value}
                </span>
              </div>
            ))}
          </div>
          {section.rows.filter((r) => r.fullWidth).map((row) => (
            <div key={`${section.title ?? "root"}-${row.label}`} className="flex flex-col min-w-0 mt-2">
              <span className="text-xs uppercase tracking-wide text-muted-foreground">
                {row.label}
              </span>
              <div className="flex items-start gap-1.5 min-w-0">
                <span className="text-sm font-mono font-medium whitespace-pre-wrap break-words min-w-0">
                  {row.value}
                </span>
                {row.copyable && <CopyButton value={row.value} />}
              </div>
            </div>
          ))}
        </div>
      ))}
    </div>
  );
}

// ── Copy Button ──────────────────────────────────────────────────────────────
interface CopyButtonProps {
  value: string;
  className?: string;
}

export function CopyButton({ value, className }: CopyButtonProps) {
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    navigator.clipboard.writeText(value).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    });
  };

  return (
    <button
      onClick={handleCopy}
      title="Copy"
      className={
        className ??
        "p-0.5 rounded text-muted-foreground hover:text-foreground hover:bg-muted transition-colors shrink-0"
      }
    >
      {copied ? (
        <Check className="size-3 text-green-500" />
      ) : (
        <Copy className="size-3" />
      )}
    </button>
  );
}
