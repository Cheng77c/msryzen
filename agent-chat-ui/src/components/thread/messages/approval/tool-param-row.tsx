import { useState } from "react";
import { ChevronRight } from "lucide-react";
import { ParamsReview } from "@/lib/params-review-interrupt";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { formatToolLabel } from "./tool-labels";

function formatValue(v: unknown): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

/** Defaults map from the catalog dict ({ key: { default, ... } }), best-effort. */
function catalogDefaults(catalog: unknown): Record<string, unknown> {
  if (!catalog || typeof catalog !== "object") return {};
  const out: Record<string, unknown> = {};
  for (const [k, entry] of Object.entries(catalog as Record<string, unknown>)) {
    if (entry && typeof entry === "object" && "default" in entry) {
      out[k] = (entry as { default: unknown }).default;
    }
  }
  return out;
}

/** A single collapsible tool row inside the submit approval body. */
export function ToolParamRow({ review }: { review: ParamsReview }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const params =
    review.display_params && Object.keys(review.display_params).length > 0
      ? review.display_params
      : (review.normalized_params ?? {});
  const entries = Object.entries(params);
  const defaults = catalogDefaults(review.param_catalog);
  const warnings = (review.warnings ?? []).filter(Boolean);
  const commandPreview = review.command_preview ?? [];

  return (
    <div className="overflow-hidden rounded-lg border border-line bg-card">
      <button
        type="button"
        onClick={() => setOpen((p) => !p)}
        className="flex w-full items-center gap-2.5 px-3 py-2 text-left hover:bg-background"
      >
        <ChevronRight
          className={cn(
            "size-3 shrink-0 text-fg-subtle transition-transform",
            open && "rotate-90",
          )}
        />
        <span className="rounded-md bg-primary px-2 py-0.5 font-mono text-[11px] font-medium text-card">
          {formatToolLabel(review.tool_name, t)}
        </span>
        <span className="text-[13px] text-fg-subtle">
          {t("approval.paramCount", { count: entries.length })}
          {warnings.length > 0 &&
            ` · ${t("approval.warningCount", { count: warnings.length })}`}
        </span>
      </button>

      {open && (
        <div className="border-t border-line bg-background px-3 py-2.5">
          {entries.length > 0 ? (
            <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 font-mono text-[12.5px]">
              {entries.map(([k, v]) => {
                const changed = k in defaults && defaults[k] !== v;
                return (
                  <div key={k} className="contents">
                    <dt className={cn("text-fg-subtle", changed && "text-brand")}>
                      {k}
                    </dt>
                    <dd className={cn("text-secondary-foreground", changed && "text-brand")}>
                      {formatValue(v)}
                      {changed && (
                        <span className="ml-1.5 text-[11px]">
                          {t("approval.changed")}
                        </span>
                      )}
                    </dd>
                  </div>
                );
              })}
            </dl>
          ) : (
            <p className="text-[12.5px] text-fg-subtle">
              {t("approval.defaultParams")}
            </p>
          )}

          {warnings.length > 0 && (
            <ul className="mt-2 space-y-0.5">
              {warnings.map((w, i) => (
                <li key={i} className="text-[12px] text-[#b8860b]">
                  {typeof w === "string" ? w : JSON.stringify(w)}
                </li>
              ))}
            </ul>
          )}

          {commandPreview.length > 0 && (
            <pre className="mt-2 overflow-x-auto rounded-md bg-muted px-2.5 py-1.5 font-mono text-[11.5px] text-fg-muted">
              {commandPreview.join(" ")}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}
