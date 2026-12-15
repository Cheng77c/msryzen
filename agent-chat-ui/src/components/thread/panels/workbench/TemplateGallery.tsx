// TemplateGallery — the tool rail's 模板 tab: GET /api/templates, searchable,
// grouped by where a template comes from. A card loads on click, or on a drop
// onto the canvas (application/x-bu-template, read by useFlowDrop).
//
// Each card says what the template is for (its description), how big it is
// and what raw data it takes; 查看步骤 reads the step list on demand. A load in
// flight shows on its card and blocks a second click from stamping it twice.
//
// 我的模板 are the ones saved here. They carry the thread and the run they were
// sedimented from, they can be deleted from their card, and the head's
// 保存为模板 writes the current canvas into one: the data this run used becomes
// empty slots and the parameters that were tuned become the template's
// defaults (backend: runtime/templates_user.py).
"use client";

import { ChevronRight, CircleAlert, RotateCw } from "lucide-react";
import React, { useCallback, useEffect, useMemo, useState } from "react";
import { toast } from "sonner";

import { TemplateEvidenceNotes, TemplateScopeControls } from "@/components/settings/presets/TemplateEvidenceNotes";
import { TemplateSaveDialog, type SaveDraft } from "@/components/settings/presets/TemplateSaveDialog";
import {
  deleteTemplate,
  isUserScope,
  readTemplate,
  saveTemplate,
  templatesListUrl,
  type PresetMetric,
  type PresetScope,
} from "@/components/settings/presets/presets-api";
import { useT } from "@/i18n";
import { useWorkbenchPaletteT } from "@/i18n/workbench-palette";

/** Where a saved template came from; only user templates have one. */
export type TemplateProvenance = {
  thread_id?: string;
  tab_id?: string;
  saved_at?: string;
  saved_by?: string;
  run?: { steps?: unknown[]; facts?: Record<string, unknown> };
};

export type TemplateLite = {
  id: string;
  label: string;
  description?: string | null;
  /** "official" (templates/official/**) or "user" (an issued template, in the workspace or global store). */
  origin?: string;
  /** Where it is stored: "workspace" | "global" for issued templates, "official" for the built-ins. */
  scope?: "workspace" | "global" | "official" | string;
  enabled?: boolean;
  /** Set by the backend when the tool schemas the template was issued against have changed. */
  stale?: boolean;
  stale_reason?: string | null;
  /** Run and metrics the template was issued from; a metric without a constraint says so. */
  evidence_summary?: { run_id?: string; metrics?: PresetMetric[] } | null;
  step_count?: number;
  provenance?: TemplateProvenance | null;
  /** Raw-file extensions the template's first step reads (".raw", ".d"…). */
  raw_types?: string[];
  /** Set on templates known to run for hours: a short tag, the estimate and a note. */
  runtime_badge?: string | null;
  estimated_runtime?: string | null;
  runtime_note?: string | null;
  /** False when submission would refuse a tool the template needs here.
   *  Absent from an older backend: then nothing is claimed. */
  runnable?: boolean;
  /** Why, tool by tool. `blocks_submit` tells a block from a doubt. */
  unavailable_tools?: TemplateToolIssue[];
};

export type TemplateToolIssue = {
  tool: string;
  state: "missing" | "disabled" | "unverified" | string;
  reason?: string | null;
  /** Submission refuses this tool: blocked, or `unverified` with no program located.
   *  Absent from an older backend, where only `unverified` was a doubt. */
  blocks_submit?: boolean;
};

type GroupId = "builtin" | "migrated" | "user";

/** Own templates first: what was saved here is what gets reused most. */
const GROUPS: GroupId[] = ["user", "builtin", "migrated"];

/** The same id can exist in both stores, so state and keys follow scope + id. */
const tplKey = (t: TemplateLite) => `${t.scope ?? ""}:${t.id}`;

/** User templates by origin; among the official ones, the migrated suite
 *  output (templates/official/migrated/) is the `fp-` id family. */
export function templateGroup(t: TemplateLite): GroupId {
  if (t.origin === "user" || isUserScope(t.scope)) return "user";
  return t.id.startsWith("fp-") ? "migrated" : "builtin";
}

export const TEMPLATE_MIME = "application/x-bu-template";

/** The id is the file name on the backend; refuse the rest here rather than
 *  round-trip a 400 the user cannot read. Same shape as templates_user.check_id. */
const ID_RE = /^[a-z0-9][a-z0-9._-]{0,63}$/;

const day = (iso?: string) => (iso ? iso.slice(0, 10) : "");

const MIGRATED_SUITE_PREFIX_RE = /^(.+?)\s+—\s+/;

/** Inside the migrated group every label opens with "<Suite> — ";
 *  the card drops it so the part that differs is what fits. */
const shortLabel = (t: TemplateLite): string => {
  const full = t.label || t.id;
  return templateGroup(t) === "migrated" ? full.replace(MIGRATED_SUITE_PREFIX_RE, "") : full;
};

/** Extract the migrated suite's display name from its official template labels. */
const migratedSuiteLabel = (templates: readonly TemplateLite[] | null): string | null => {
  for (const t of templates ?? []) {
    if (templateGroup(t) !== "migrated") continue;
    const match = MIGRATED_SUITE_PREFIX_RE.exec(t.label || "");
    if (match?.[1]) return match[1];
  }
  return null;
};

/** The tools that stop a template from loading, and those only doubted. */
function toolIssues(t: TemplateLite): { blocking: TemplateToolIssue[]; doubted: TemplateToolIssue[] } {
  const all = t.unavailable_tools ?? [];
  const blocks = (i: TemplateToolIssue) => i.blocks_submit ?? i.state !== "unverified";
  return {
    blocking: t.runnable === false ? all.filter(blocks) : [],
    doubted: all.filter((i) => !blocks(i)),
  };
}

/** A template's step list as read for the 查看步骤 preview. */
type Preview = "loading" | "error" | string[];

export function TemplateGallery({
  onLoad,
  threadId,
  tabId,
  stepCount = 0,
  saveBlockedReason,
  toolLabel = (name) => name,
}: {
  /** Loads the template; a returned promise keeps its card busy until it settles. */
  onLoad: (templateId: string, scope?: PresetScope) => void | Promise<void>;
  /** The thread whose canvas 保存为模板 saves. Without one, saving is off. */
  threadId?: string | null;
  /** Which tab to save; the backend takes the active one when omitted. */
  tabId?: string | null;
  /** Steps on that tab — an empty canvas has nothing to save. */
  stepCount?: number;
  /** Why the canvas cannot become a template (a step has not run through); saving is then off. */
  saveBlockedReason?: string | null;
  /** Display name of a tool id, for the step preview. */
  toolLabel?: (tool: string) => string;
}) {
  // `t` 在这个文件里是模板项的循环变量，翻译函数只好叫 `tr`。
  const tr = useT();
  const wp = useWorkbenchPaletteT();
  const [templates, setTemplates] = useState<TemplateLite[] | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [collapsed, setCollapsed] = useState<ReadonlySet<GroupId>>(() => new Set());
  const [reload, setReload] = useState(0);
  const [draft, setDraft] = useState<SaveDraft | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [pendingDelete, setPendingDelete] = useState<string | null>(null);
  const [applying, setApplying] = useState<string | null>(null);
  const [previews, setPreviews] = useState<Record<string, Preview>>({});
  const [open, setOpen] = useState<ReadonlySet<string>>(() => new Set());

  // Fetched each time the tab opens — and after a save or a delete: the
  // backend re-reads templates/ per call, so the list is always current.
  useEffect(() => {
    let cancelled = false;
    setFailed(null);
    // A save can overwrite a template under the same id: read its steps afresh.
    setPreviews({});
    void (async () => {
      try {
        const r = await fetch(templatesListUrl(threadId), { cache: "no-store" });
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const body = (await r.json()) as { templates?: TemplateLite[] };
        if (!cancelled) {
          setTemplates(body.templates ?? []);
          setFailed(null);
        }
      } catch (err) {
        if (!cancelled) setFailed(err instanceof Error ? err.message : String(err));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [reload, threadId]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const all = templates ?? [];
    if (!q) return all;
    return all.filter((t) =>
      [t.id, t.label, t.description ?? ""].some((s) => s.toLowerCase().includes(q)),
    );
  }, [templates, query]);

  const toolState = (state: string) =>
    state === "missing" || state === "disabled" || state === "unverified"
      ? wp(`wbPal.tpl.state.${state}` as const)
      : state;
  const issueLine = (i: TemplateToolIssue) =>
    wp("wbPal.tpl.toolState", {
      tool: toolLabel(i.tool),
      state: toolState(i.state),
      reason: i.reason ?? "",
    });

  const apply = (t: TemplateLite) => {
    const { blocking } = toolIssues(t);
    if (t.runnable === false) {
      toast.warning(
        wp("wbPal.tpl.blocked", {
          label: t.label || t.id,
          reasons: blocking.map(issueLine).join(tr("common.semicolonSeparator")),
        }),
      );
      return;
    }
    if (applying) return;
    setApplying(tplKey(t));
    const loaded = isUserScope(t.scope) ? onLoad(t.id, t.scope) : onLoad(t.id);
    void Promise.resolve(loaded).finally(() => setApplying(null));
  };

  // The step list is read once per template, the first time it is opened.
  const togglePreview = (tpl: TemplateLite) => {
    const id = tplKey(tpl);
    setOpen((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
    const known = previews[id];
    if (known && known !== "error") return;
    setPreviews((p) => ({ ...p, [id]: "loading" }));
    void (async () => {
      try {
        const body = await readTemplate(tpl.id, threadId, tpl.scope);
        setPreviews((p) => ({
          ...p,
          [id]: (body.steps ?? []).map((st) => (st.tool ? toolLabel(st.tool) : st.step_id ?? "")),
        }));
      } catch {
        setPreviews((p) => ({ ...p, [id]: "error" }));
      }
    })();
  };

  const toggle = (g: GroupId) =>
    setCollapsed((prev) => {
      const next = new Set(prev);
      if (next.has(g)) next.delete(g);
      else next.add(g);
      return next;
    });

  const canSave = Boolean(threadId) && stepCount > 0 && !saveBlockedReason;
  const saveHint = saveBlockedReason
    ? wp("wbPal.tpl.saveBlockedTitle", { reason: saveBlockedReason })
    : tr("template.saveNeedsSteps");

  const save = useCallback(async () => {
    if (!draft) return;
    const id = draft.id.trim();
    if (!ID_RE.test(id)) {
      toast.error(tr("template.badId"));
      return;
    }
    setSaving(true);
    setSaveError(null);
    try {
      const count = await saveTemplate(id, {
        thread_id: threadId ?? "",
        tab_id: tabId ?? null,
        label: draft.label.trim() || id,
        description: draft.description.trim() || null,
        scope: draft.scope,
      });
      toast.success(tr("template.saved", { label: draft.label.trim() || id, count }));
      setDraft(null);
      setReload((n) => n + 1);
    } catch (err) {
      // A 422 EVIDENCE_NOT_ELIGIBLE carries the reason the canvas cannot be issued.
      const reason = err instanceof Error ? err.message : String(err);
      setSaveError(wp("wbPal.tpl.saveRefused", { reason }));
      toast.error(tr("template.saveFailed", { error: reason }));
    } finally {
      setSaving(false);
    }
  }, [draft, tabId, threadId, tr, wp]);

  const remove = useCallback(
    async (t: TemplateLite) => {
      setPendingDelete(null);
      try {
        await deleteTemplate(t.id, t.scope, threadId);
        toast.success(tr("template.deleted", { label: t.label || t.id }));
        setReload((n) => n + 1);
      } catch (err) {
        toast.error(
          tr("template.deleteFailed", {
            error: err instanceof Error ? err.message : String(err),
          }),
        );
      }
    },
    [tr, threadId],
  );

  const searching = query.trim() !== "";
  const migratedSuite = migratedSuiteLabel(templates);
  const groupLabel = (g: GroupId) => {
    if (g === "user") return wp("wbPal.tpl.groupUser");
    if (g === "builtin") return tr("template.group.builtin");
    return migratedSuite
      ? tr("template.group.migrated", { suite: migratedSuite })
      : tr("template.group.migratedFallback");
  };

  let body: React.ReactNode;
  if (failed !== null)
    body = (
      <div className="wb-pal-state" role="alert" data-testid="wb-tpl-error">
        <CircleAlert size={18} strokeWidth={1.6} className="wb-pal-state__icon" aria-hidden />
        <div className="wb-pal-state__title">{wp("wbPal.tpl.loadFailed")}</div>
        <div className="wb-pal-state__reason">{failed}</div>
        <button type="button" className="wb-ghost" onClick={() => setReload((n) => n + 1)}>
          <RotateCw size={13} strokeWidth={1.6} aria-hidden />
          {wp("wbPal.retry")}
        </button>
      </div>
    );
  else if (templates === null)
    body = (
      <div className="wb-pal-skeleton" role="status" aria-label={tr("template.loading")}>
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="wb-skel wb-skel--card" aria-hidden />
        ))}
      </div>
    );
  else if (filtered.length === 0)
    body = <div className="bu-tpl-empty">{tr("template.empty")}</div>;
  else {
    body = GROUPS.map((g) => {
      const items = filtered.filter((t) => templateGroup(t) === g);
      // An empty 我的模板 still shows (unless a search hid it), to say how to fill it.
      if (items.length === 0 && (g !== "user" || searching)) return null;
      const isCollapsed = collapsed.has(g);
      return (
        <div key={g} className="bu-palette__group" data-testid={`wb-tpl-group-${g}`}>
          <button
            type="button"
            className="bu-palette__group-toggle"
            aria-expanded={!isCollapsed}
            onClick={() => toggle(g)}
          >
            <ChevronRight
              className={"bu-palette__caret" + (isCollapsed ? "" : " bu-palette__caret--open")}
              size={12}
              strokeWidth={1.6}
              aria-hidden
            />
            <span className="bu-palette__group-name">{groupLabel(g)}</span>
            <span className="bu-palette__group-count">{items.length}</span>
          </button>
          {!isCollapsed && items.length === 0 && (
            <div className="wb-tpl-user-empty">{wp("wbPal.tpl.userEmpty")}</div>
          )}
          {!isCollapsed && items.length > 0 && (
            <div className="bu-tpl-list">
              {items.map((t) => {
                const key = tplKey(t);
                const busy = applying === key;
                const preview = previews[key];
                const expanded = open.has(key);
                const runtime = [t.estimated_runtime, t.runtime_note].filter(Boolean).join(" ");
                const { blocking, doubted } = toolIssues(t);
                const blocked = t.runnable === false;
                return (
                <div
                  key={key}
                  data-scope={t.scope}
                  role="button"
                  tabIndex={0}
                  draggable={!blocked}
                  aria-busy={busy || undefined}
                  aria-disabled={blocked || undefined}
                  className={
                    "bu-tpl-card wb-tpl-card" +
                    (busy ? " wb-tpl-card--busy" : "") +
                    (blocked ? " wb-tpl-card--unavailable" : "")
                  }
                  data-testid={`wb-tpl-${t.id}`}
                  // The card clamps the description; the title carries it whole.
                  title={[t.label || t.id, t.description, ...blocking.map(issueLine)]
                    .filter(Boolean)
                    .join("\n")}
                  onClick={() => apply(t)}
                  onKeyDown={(e) => {
                    if (e.target !== e.currentTarget) return;
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      apply(t);
                    }
                  }}
                  onDragStart={(e) => {
                    e.dataTransfer.setData(TEMPLATE_MIME, t.id);
                    e.dataTransfer.effectAllowed = "copy";
                  }}
                >
                  <div className="bu-tpl-card__heading">
                    <div className="bu-tpl-card__label">{shortLabel(t)}</div>
                    {t.runtime_badge && (
                      <span className="bu-tpl-card__badge" title={runtime || undefined}>
                        {t.runtime_badge}
                      </span>
                    )}
                    {isUserScope(t.scope) && (
                      <TemplateScopeControls scope={t.scope} id={t.id} onDelete={() => setPendingDelete(key)} />
                    )}
                  </div>
                  {t.description && <div className="wb-tpl-card__desc">{t.description}</div>}
                  <TemplateEvidenceNotes stale={t.stale} staleReason={t.stale_reason} evidence={t.evidence_summary} />
                  {blocked && (
                    <div className="wb-tpl-card__why" data-testid={`wb-tpl-why-${t.id}`}>
                      <span className="wb-tpl-card__tag">{wp("wbPal.tpl.unrunnable")}</span>
                      <div>{wp("wbPal.tpl.unrunnableWhy")}</div>
                      <ul>
                        {blocking.map((i) => (
                          <li key={i.tool}>{issueLine(i)}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                  {doubted.length > 0 && (
                    <div className="wb-tpl-card__note" data-testid={`wb-tpl-note-${t.id}`}>
                      <div>{wp("wbPal.tpl.unverified")}</div>
                      <ul>
                        {doubted.map((i) => (
                          <li key={i.tool}>{issueLine(i)}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                  <div className="wb-tpl-card__meta">
                    {busy ? (
                      <span>{wp("wbPal.tpl.applying")}</span>
                    ) : (
                      <span className="wb-tpl-card__facts">
                        {[
                          typeof t.step_count === "number"
                            ? wp("wbPal.tpl.steps", { count: t.step_count })
                            : null,
                          t.raw_types?.length
                            ? wp("wbPal.tpl.rawTypes", { types: t.raw_types.join(" / ") })
                            : null,
                          t.provenance?.saved_at
                            ? t.provenance.run
                              ? tr("template.fromRun", { date: day(t.provenance.saved_at) })
                              : tr("template.savedAt", { date: day(t.provenance.saved_at) })
                            : null,
                        ]
                          .filter(Boolean)
                          .join(" · ")}
                      </span>
                    )}
                    <button
                      type="button"
                      className="wb-tpl-card__more"
                      aria-expanded={expanded}
                      data-testid={`wb-steps-${t.id}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        togglePreview(t);
                      }}
                    >
                      {expanded ? wp("wbPal.tpl.hideSteps") : wp("wbPal.tpl.showSteps")}
                    </button>
                  </div>
                  {expanded && (
                    <div className="wb-tpl-steps" onClick={(e) => e.stopPropagation()}>
                      {preview === "loading" || preview === undefined ? (
                        wp("wbPal.tpl.stepsLoading")
                      ) : preview === "error" ? (
                        wp("wbPal.tpl.stepsFailed")
                      ) : (
                        <ol>
                          {preview.map((name, i) => (
                            <li key={i}>{name}</li>
                          ))}
                        </ol>
                      )}
                    </div>
                  )}
                  {pendingDelete === key && (
                    <div className="bu-tpl-card__runtime" onClick={(e) => e.stopPropagation()}>
                      {tr("template.deleteAsk")}
                      <button
                        type="button"
                        className="wb-ghost"
                        data-testid={`wb-del-ok-${t.id}`}
                        onClick={(e) => {
                          e.stopPropagation();
                          void remove(t);
                        }}
                      >
                        {tr("common.delete")}
                      </button>
                      <button
                        type="button"
                        className="wb-ghost"
                        onClick={(e) => {
                          e.stopPropagation();
                          setPendingDelete(null);
                        }}
                      >
                        {tr("common.cancel")}
                      </button>
                    </div>
                  )}
                </div>
                );
              })}
            </div>
          )}
        </div>
      );
    });
  }

  return (
    <div className="bu-palette">
      <div className="wb-tpl-head">
        <input
          type="search"
          className="bu-tpl-search"
          placeholder={tr("template.search")}
          aria-label={tr("template.search")}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <div className="wb-tpl-head__row">
          {templates !== null && (
            <div className="bu-tpl-count">
              {tr("template.count", { count: filtered.length })}
            </div>
          )}
          <button
            type="button"
            className="wb-ghost"
            data-testid="wb-tpl-save"
            disabled={!canSave}
            title={canSave ? tr("template.saveAction") : saveHint}
            onClick={() => {
              setSaveError(null);
              setDraft({ id: "", label: "", description: "", scope: "workspace" });
            }}
          >
            {tr("template.saveAction")}
          </button>
        </div>
        {saveBlockedReason && (
          <div className="wb-pal-hint" data-testid="wb-tpl-save-blocked">
            {wp("wbPal.tpl.saveBlockedTitle", { reason: saveBlockedReason })}
          </div>
        )}
        <div className="wb-pal-hint">{wp("wbPal.tpl.hint")}</div>
      </div>
      <div className="bu-palette__scroll">{body}</div>
      {draft && (
        <TemplateSaveDialog
          draft={draft}
          saving={saving}
          error={saveError}
          onChange={setDraft}
          onCancel={() => setDraft(null)}
          onConfirm={() => void save()}
        />
      )}
    </div>
  );
}
