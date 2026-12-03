"use client";

import { useEffect, useRef, useState } from "react";

import { CheckCircle2, ChevronRight, Clock, Loader2, Play } from "lucide-react";

import { useLang, type Translator } from "@/i18n";
import { useDemoQueueT } from "@/i18n/demo-queue";
import { cn } from "@/lib/utils";
import { resolveBrowserApiBase } from "@/lib/backend-url";
import { addOwnedThread } from "@/lib/owned-threads";

type Preset = {
  id: string;
  kind?: "live" | "example";
  thread_id?: string;
  title: { zh: string; en: string };
  description: { zh: string; en: string };
  duration_minutes?: number;
  model?: { zh: string; en: string };
  note?: { zh: string; en: string };
  cover_url?: string;
  group?: { zh: string; en: string };
  step?: number;
  prompt_languages?: { zh: "zh" | "en"; en: "zh" | "en" };
};

type RequestState = {
  status: "queued" | "preparing" | "started" | "failed" | "full";
  ticket_id?: string;
  thread_id?: string;
  ahead?: number;
  limit?: number;
};

const STEP_EN = /^(.+?),?\s+step\s+(\d+)\s*:\s*(.+)$/i;
const STEP_ZH = /^(.+?)第\s*([\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\d]+)\s*步\s*[:：]\s*(.+)$/;
// Code points of the Chinese numerals one to ten.
const ZH_DIGITS = [0x4e00, 0x4e8c, 0x4e09, 0x56db, 0x4e94, 0x516d, 0x4e03, 0x516b, 0x4e5d, 0x5341];
// 时长已在卡片元信息中单独展示，标题末尾的“(≈4 min)”类括注在卡片上省略。
const TRAILING_DURATION = /\s*[（(]\s*[≈约~]\s*\d+\s*(?:min|分钟)\s*[)）]\s*$/;

type CardView = { preset: Preset; title: string; group?: string; step?: number };
type Block = { kind: "cards"; items: CardView[] } | { kind: "group"; name: string; items: CardView[] };

/** 同一研究的分步卡：优先用预设的 group/step 字段，缺省时从标题的“step N:”/“第N步：”推导。 */
function toView(preset: Preset, lang: "zh" | "en"): CardView {
  const raw = preset.title[lang].replace(TRAILING_DURATION, "");
  const match = raw.match(lang === "zh" ? STEP_ZH : STEP_EN) ?? raw.match(lang === "zh" ? STEP_EN : STEP_ZH);
  const derivedStep = match
    ? (/^\d+$/.test(match[2]) ? Number(match[2]) : ZH_DIGITS.indexOf(match[2].charCodeAt(0)) + 1) || undefined
    : undefined;
  const group = preset.group?.[lang] ?? (match && derivedStep ? match[1].trim() : undefined);
  const step = preset.step ?? derivedStep;
  const stripped = match && group && derivedStep ? match[3].trim() : raw;
  const title = stripped.charAt(0).toUpperCase() + stripped.slice(1);
  return { preset, title, group, step };
}

function toBlocks(presets: Preset[], lang: "zh" | "en"): Block[] {
  const views = presets.map((preset) => toView(preset, lang));
  const members = new Map<string, CardView[]>();
  for (const view of views) {
    if (view.group && view.step) members.set(view.group, [...(members.get(view.group) ?? []), view]);
  }
  const singles: CardView[] = [];
  const groups: Block[] = [];
  const emitted = new Set<string>();
  for (const view of views) {
    const family = view.group && view.step ? members.get(view.group)! : undefined;
    if (family && family.length >= 2) {
      if (emitted.has(view.group!)) continue;
      emitted.add(view.group!);
      groups.push({ kind: "group", name: view.group!, items: [...family].sort((x, y) => x.step! - y.step!) });
      continue;
    }
    // 成员不足两张时按普通卡呈现，并还原完整标题。
    singles.push(family ? { ...view, title: view.preset.title[lang].replace(TRAILING_DURATION, "") } : view);
  }
  // 不成组的卡连续排在前，成组容器占满整行排在后，保持各自在预设中的相对顺序。
  const blocks: Block[] = singles.length ? [{ kind: "cards", items: singles }, ...groups] : groups;
  return blocks;
}

const TIME_STATEMENT = /\d+\s*(?:[\u2013-]\s*\d+\s*)?(?:min|minutes|\u5206\u949f)/i;

/** 卡片已单独展示用时，note 中纯用时的句子不再重复，只保留其余提示（如“可能只完成部分步骤”）。 */
function visibleNote(note: string | undefined, hasDuration: boolean): string | null {
  if (!note) return null;
  if (!hasDuration) return note;
  const rest = note.split(/(?<=[.\u3002])\s*/).filter((sentence) => sentence && !TIME_STATEMENT.test(sentence));
  return rest.length ? rest.join(" ") : null;
}

const base = () => resolveBrowserApiBase() || "/api";

function DemoPendingNotice({ pending }: { pending: RequestState | null }) {
  const { t } = useLang();
  const tQueue = useDemoQueueT();
  if (!pending) return null;
  if (pending.status === "full" || pending.status === "failed") {
    return (
      <p role="status" className="text-xs text-fg-muted">
        {pending.status === "full" ? t("demo.queueFull") : t("demo.failed")}
      </p>
    );
  }
  if (pending.status === "queued" && pending.limit != null) {
    return (
      <p data-testid="demo-queue-detail" className="text-xs text-fg-muted">
        {tQueue("demo.queuedDetail", { count: pending.ahead ?? 0, limit: pending.limit })}
      </p>
    );
  }
  return null;
}

type RowContext = {
  lang: "zh" | "en";
  busy: boolean;
  activeId: string | null;
  pending: RequestState | null;
  onStarted: (threadId: string) => void;
  onStart: (id: string) => void;
  t: Translator;
};

type RowMeta = {
  example: boolean;
  disabled: boolean;
  active: boolean;
  colorClass: string;
  actionLabel: string;
  duration: string | null;
  fallback: string | null;
  note: string | null;
  ariaLabel: string;
  titleText: string;
};

function rowMeta(preset: Preset, ctx: RowContext): RowMeta {
  const { lang, busy, activeId, t } = ctx;
  const example = preset.kind === "example";
  const disabled = !example && busy;
  const active = disabled && activeId === preset.id;
  const action = t(example ? "demo.viewExample" : "demo.start");
  const duration = preset.duration_minutes != null
    ? t(example ? "demo.rowDurationDone" : "demo.rowDurationLive", { minutes: preset.duration_minutes })
    : null;
  const promptLanguage = preset.prompt_languages?.[lang];
  const fallback = !example && promptLanguage && promptLanguage !== lang
    ? t(promptLanguage === "zh" ? "demo.promptLanguage.zh" : "demo.promptLanguage.en")
    : null;
  const fullTitle = preset.title[lang];
  const note = visibleNote(preset.note?.[lang], preset.duration_minutes != null);
  return {
    example,
    disabled,
    active,
    colorClass: example ? "text-success" : "text-brand",
    actionLabel: t(example ? "demo.rowView" : "demo.rowStart"),
    duration,
    fallback,
    note,
    ariaLabel: `${action}: ${fullTitle}${fallback ? ` (${fallback})` : ""}`,
    titleText: [fullTitle, preset.description[lang], preset.note?.[lang], fallback].filter(Boolean).join("\n"),
  };
}

type RowSubtitleProps = {
  active: boolean;
  pending: RequestState | null;
  description: string;
  note: string | null;
  fallback: string | null;
  t: Translator;
};

function RowSubtitle({ active, pending, description, note, fallback, t }: RowSubtitleProps) {
  if (active) {
    return (
      <span role="status" className="mt-0.5 flex items-center gap-1.5 text-xs font-medium text-brand">
        <Loader2 className="h-3 w-3 shrink-0 animate-spin" strokeWidth={2} aria-hidden />
        {pending?.status === "queued" ? t("demo.queued", { count: pending.ahead ?? 0 }) : t("demo.preparing")}
      </span>
    );
  }
  return (
    <span className="mt-0.5 block truncate text-xs leading-[1.45] text-fg-muted">
      <span>{description}</span>
      {note && <> · <span className="text-fg-subtle">{note}</span></>}
      {fallback && <> · <span className="text-fg-subtle">{fallback}</span></>}
    </span>
  );
}

type PresetRowProps = {
  view: CardView;
  grouped: boolean;
  ctx: RowContext;
};

function PresetRow({ view, grouped, ctx }: PresetRowProps) {
  const { preset } = view;
  const { lang, pending, onStarted, onStart, t } = ctx;
  const meta = rowMeta(preset, ctx);
  const Icon = meta.example ? CheckCircle2 : Play;
  const handleClick = () => (meta.example && preset.thread_id ? onStarted(preset.thread_id) : onStart(preset.id));

  return (
    <li>
      <button
        type="button"
        disabled={meta.disabled}
        aria-busy={meta.active || undefined}
        data-active={meta.active || undefined}
        data-kind={meta.example ? "example" : "live"}
        aria-label={meta.ariaLabel}
        title={meta.titleText}
        onClick={handleClick}
        className={cn(
          "group/row flex w-full min-w-0 items-center gap-3 px-3 py-2.5 text-left",
          "transition-colors duration-150 hover:bg-hover/50",
          "focus-visible:relative focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring",
          "disabled:pointer-events-none disabled:opacity-50",
          grouped && "pl-6",
          meta.active && "bg-brand/5 disabled:opacity-100",
        )}
      >
        <Icon className={cn("h-4 w-4 shrink-0", meta.colorClass)} strokeWidth={meta.example ? 2 : 1.75} aria-hidden />
        <span className="min-w-0 flex-1">
          <span className="flex min-w-0 items-baseline gap-2">
            {grouped && view.step != null && (
              <span className="shrink-0 text-[11px] font-medium tabular-nums text-fg-subtle">
                {t("demo.step", { n: view.step })}
              </span>
            )}
            <span className="truncate text-[13px] font-medium leading-5 text-foreground">{view.title}</span>
          </span>
          <RowSubtitle
            active={meta.active}
            pending={pending}
            description={preset.description[lang]}
            note={meta.note}
            fallback={meta.fallback}
            t={t}
          />
        </span>
        {meta.duration && (
          <span className="hidden shrink-0 items-center gap-1 text-[11px] tabular-nums text-fg-subtle sm:inline-flex">
            <Clock className="h-3 w-3 shrink-0" strokeWidth={1.75} aria-hidden />
            {meta.duration}
          </span>
        )}
        <span className={cn("inline-flex w-14 shrink-0 items-center justify-end gap-0.5 text-xs font-medium", meta.colorClass)}>
          {meta.actionLabel}
          <ChevronRight className="h-3.5 w-3.5 transition-transform duration-150 group-hover/row:translate-x-0.5" aria-hidden />
        </span>
      </button>
    </li>
  );
}

type PresetSectionProps = {
  label: string;
  hint: string;
  items: Preset[];
  ctx: RowContext;
};

function PresetSection({ label, hint, items, ctx }: PresetSectionProps) {
  const { lang, t } = ctx;
  const list = "divide-y divide-line";
  const renderRows = (views: CardView[], grouped: boolean) =>
    views.map((view) => <PresetRow key={view.preset.id} view={view} grouped={grouped} ctx={ctx} />);

  return (
    <div>
      <div className="mb-2">
        <div className="flex items-center gap-2">
          <h3 className="text-xs font-medium text-foreground">{label}</h3>
          <span className="h-px flex-1 bg-line" aria-hidden />
        </div>
        <p className="mt-0.5 text-[11px] leading-4 text-fg-subtle">{hint}</p>
      </div>
      <div className="overflow-hidden rounded-lg border border-line bg-background">
        {toBlocks(items, lang).map((block, index) => (
          block.kind === "cards" ? (
            <ul key={`c${index}`} className={cn(list, index > 0 && "border-t border-line")}>
              {renderRows(block.items, false)}
            </ul>
          ) : (
            <div
              key={`g${block.name}`}
              role="group"
              aria-label={block.name}
              className={cn(index > 0 && "border-t border-line")}
            >
              <div className="flex items-baseline gap-2 bg-muted/40 px-3 py-1.5">
                <h4 className="min-w-0 truncate text-xs font-medium text-foreground" title={block.name}>{block.name}</h4>
                <span className="shrink-0 text-[11px] text-fg-subtle">{t("demo.groupSteps", { count: block.items.length })}</span>
              </div>
              <ul className={list}>{renderRows(block.items, true)}</ul>
            </div>
          )
        ))}
      </div>
    </div>
  );
}

export function DemoPresets({ onStarted }: { onStarted: (threadId: string) => void }) {
  const { lang, t } = useLang();
  const [presets, setPresets] = useState<Preset[]>([]);
  const [pending, setPending] = useState<RequestState | null>(null);
  const [activeId, setActiveId] = useState<string | null>(null);
  const mounted = useRef(true);
  const busyRef = useRef(false);

  useEffect(() => {
    mounted.current = true;
    const controller = new AbortController();
    void fetch(`${base()}/demo-presets`, { signal: controller.signal })
      .then((response) => response.ok ? response.json() : { presets: [] })
      .then((data) => {
        if (mounted.current && Array.isArray(data.presets)) setPresets(data.presets);
      })
      .catch(() => {});
    return () => {
      mounted.current = false;
      controller.abort();
    };
  }, []);

  async function start(id: string) {
    if (busyRef.current) return;
    busyRef.current = true;
    setActiveId(id);
    setPending({ status: "preparing" });
    try {
      const response = await fetch(`${base()}/demo-presets/${encodeURIComponent(id)}/start`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ language: lang }),
      });
      if (response.status === 429) {
        busyRef.current = false;
        if (mounted.current) setPending({ status: "full" });
        return;
      }
      if (!response.ok) throw new Error("start failed");
      let state: RequestState = await response.json();
      const ticket = state.ticket_id;
      while (mounted.current) {
        setPending(state);
        if (state.status === "started" && state.thread_id) {
          addOwnedThread(state.thread_id);
          onStarted(state.thread_id);
          return;
        }
        if (state.status === "failed" || !ticket) throw new Error("start failed");
        await new Promise((resolve) => setTimeout(resolve, 800));
        if (!mounted.current) return;
        const next = await fetch(`${base()}/demo-presets/requests/${encodeURIComponent(ticket)}`);
        if (!next.ok) throw new Error("status failed");
        state = await next.json();
      }
    } catch {
      busyRef.current = false;
      if (mounted.current) setPending({ status: "failed" });
    }
  }

  const examples = presets.filter((preset) => preset.kind === "example" && preset.thread_id);
  const livePresets = presets.filter((preset) => preset.kind !== "example");
  if (examples.length === 0 && livePresets.length === 0) return null;

  const busy = !!pending && pending.status !== "failed" && pending.status !== "full";
  const ctx: RowContext = { lang, busy, activeId, pending, onStarted, onStart: (id) => void start(id), t };
  const sections = [
    { key: "examples", label: t("demo.examples"), hint: t("demo.examplesHint"), items: examples },
    { key: "live", label: t("demo.live"), hint: t("demo.liveHint"), items: livePresets },
  ].filter((sec) => sec.items.length > 0);

  return (
    <section className="w-full max-w-[47.5rem] space-y-5 px-2 lg:max-w-[64rem]" aria-label={t("demo.heading")}>
      {/* Side by side on wide screens, so what a reviewer can start is on the first screen too. */}
      <div className={cn("grid grid-cols-1 items-start gap-5", examples.length > 0 && livePresets.length > 0 && "lg:grid-cols-2")}>
        {sections.map((sec) => (
          <PresetSection key={sec.key} label={sec.label} hint={sec.hint} items={sec.items} ctx={ctx} />
        ))}
      </div>
      <DemoPendingNotice pending={pending} />
    </section>
  );
}
