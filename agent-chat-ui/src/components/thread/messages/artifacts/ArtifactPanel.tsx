import type { ComponentType, ReactNode } from "react";
import { useEffect, useMemo, useState } from "react";
import {
  Check, Code2, Copy, Download, Eye, Maximize2, Minimize2, RotateCcw,
} from "lucide-react";

import { useT } from "@/i18n";
import { useFilesArtifactsT } from "@/i18n/files-artifacts";
import { cn } from "@/lib/utils";

import type { ArtifactDescriptor } from "./ArtifactCard";
import { resolveArtifactUrl } from "./lib/artifact-url";
import { CodeViewer } from "./viewers/CodeViewer";
import { HtmlViewer } from "./viewers/HtmlViewer";
import { ImageViewer } from "./viewers/ImageViewer";
import { MarkdownViewer } from "./viewers/MarkdownViewer";
import { SourceViewer } from "./viewers/SourceViewer";
import { TableViewer } from "./viewers/TableViewer";

type ViewerProps = { artifact: ArtifactDescriptor };
type ViewMode = "preview" | "source";

export const ARTIFACT_VIEWER_KINDS = [
  "code",
  "image",
  "html",
  "markdown",
  "table",
  "text",
  "svg",
] as const;

export const ARTIFACT_VIEWERS: Record<string, ComponentType<ViewerProps>> = {
  code: CodeViewer,
  html: HtmlViewer,
  markdown: MarkdownViewer,
  table: TableViewer,
  image: ImageViewer,
  text: MarkdownViewer,
  svg: HtmlViewer,
};

/** 头部工具按钮的文字：头部宽度不足 48rem 时收起，只留图标（title / aria-label 仍在）。 */
const LABEL = "hidden @3xl:inline";
const TOOL_BUTTON =
  "inline-flex h-8 items-center gap-1.5 rounded-lg px-2 text-xs font-medium text-fg-muted hover:bg-hover hover:text-foreground @3xl:px-2.5";
/** 工具按钮分组之间的竖线。 */
const DIVIDER = <span aria-hidden className="mx-1 h-4 w-px bg-line" />;

export function ArtifactPanel({
  artifact,
  heading,
}: ViewerProps & {
  /** 头部左侧（图标、标题、切换菜单），与工具按钮同在一行。 */
  heading?: ReactNode;
}) {
  const t = useT();
  const fa = useFilesArtifactsT();
  // 全屏查看。产物面板住在工作区坞里，坞宽最多 1200 px——实测一份普通宽表报告
  // 需要 2399 px，坞拖到顶也不够（测量见 c2-logs/bugfix-fe/b15-width.json）。
  // 也就是说「把默认宽度调大」救不了它，宽内容要的是整个窗口。工作台页眉的全屏
  // 是同一套做法。
  const [full, setFull] = useState(false);
  useEffect(() => {
    if (!full) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setFull(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [full]);

  const stableArtifact = useMemo(
    () => artifact,
    [
      artifact.artifact_id,
      artifact.version,
      artifact.title,
      artifact.kind,
      artifact.mime,
      artifact.bytes,
      artifact.sha256,
      artifact.url,
      artifact.provenance,
    ],
  );
  const [versions, setVersions] = useState<ArtifactDescriptor[]>([
    stableArtifact,
  ]);
  const [selected, setSelected] = useState(stableArtifact);
  const [mode, setMode] = useState<ViewMode>("preview");
  const [copyState, setCopyState] = useState<"idle" | "copied" | "failed">(
    "idle",
  );
  const versionsUrl = useMemo(() => {
    const source = new URL(artifact.url, window.location.origin);
    const params = new URLSearchParams();
    const threadId = source.searchParams.get("thread_id");
    if (threadId) params.set("thread_id", threadId);
    return resolveArtifactUrl(
      `/artifacts/${encodeURIComponent(artifact.artifact_id)}/versions?${params}`,
    );
  }, [artifact.artifact_id, artifact.url]);

  useEffect(() => {
    const controller = new AbortController();
    setSelected(stableArtifact);
    setVersions([stableArtifact]);
    fetch(versionsUrl, { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.json();
      })
      .then((body: { versions?: ArtifactDescriptor[] }) => {
        if (Array.isArray(body.versions) && body.versions.length > 0) {
          setVersions(body.versions);
          setSelected(
            body.versions.find(
              (item) => item.version === stableArtifact.version,
            ) ?? body.versions.at(-1)!,
          );
        }
      })
      .catch(() => undefined);
    return () => controller.abort();
  }, [stableArtifact, versionsUrl]);

  const Viewer = selected.kind ? ARTIFACT_VIEWERS[selected.kind] : undefined;
  const latestVersion = versions.at(-1)?.version ?? selected.version;

  async function revertToSelected() {
    const separator = versionsUrl.includes("?") ? "&" : "?";
    const response = await fetch(
      `${versionsUrl}${separator}after_version=${selected.version}`,
      { method: "DELETE" },
    );
    if (!response.ok) return;
    setVersions((items) =>
      items.filter((item) => item.version <= selected.version),
    );
  }

  // 图片复制的是链接（按钮也这么写），其余复制正文。失败要说出来，不能静默。
  const copiesLink = selected.kind === "image";
  async function copyArtifact() {
    try {
      const value = copiesLink
        ? resolveArtifactUrl(selected.url)
        : await fetch(resolveArtifactUrl(selected.url)).then((response) => {
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            return response.text();
          });
      await navigator.clipboard.writeText(value);
      setCopyState("copied");
    } catch {
      setCopyState("failed");
    }
    window.setTimeout(() => setCopyState("idle"), 1400);
  }

  const copyLabel =
    copyState === "copied"
      ? t("artifact.copied")
      : copyState === "failed"
        ? fa("fa.art.copyFailed")
        : copiesLink
          ? fa("fa.art.copyLink")
          : t("artifact.copy");
  const fullLabel = full
    ? t("artifact.exitFullscreen")
    : t("artifact.fullscreen");

  return (
    <div
      data-testid="artifact-panel"
      data-fullscreen={full ? "on" : "off"}
      className={cn(
        "flex flex-col bg-card",
        full ? "fixed inset-0 z-50 h-screen w-screen" : "h-full",
      )}
    >
      {/* 一行头部：左边标题与切换菜单，右边工具按钮。窄了只收文字，不折行。 */}
      <div className="@container flex h-12 shrink-0 items-center gap-2 border-b border-line bg-card px-3">
        <div className="min-w-0 flex-1">{heading}</div>

        <div className="flex shrink-0 items-center gap-1">
          <div className="inline-flex rounded-lg bg-muted p-0.5">
            {(
              [
                ["preview", Eye, t("artifact.preview")],
                ["source", Code2, t("artifact.source")],
              ] as const
            ).map(([value, Icon, label]) => (
              <button
                key={value}
                type="button"
                aria-label={label}
                title={label}
                aria-pressed={mode === value}
                onClick={() => setMode(value)}
                className={cn(
                  "inline-flex h-7 items-center gap-1.5 rounded-md px-2 text-xs font-medium transition-colors @3xl:px-2.5",
                  mode === value
                    ? "bg-background text-foreground shadow-sm"
                    : "text-fg-muted hover:text-foreground",
                )}
              >
                <Icon className="size-3.5" />
                <span className={LABEL}>{label}</span>
              </button>
            ))}
          </div>

          {versions.length > 1 && (
            <>
              <label
                htmlFor={`artifact-version-${artifact.artifact_id}`}
                className="sr-only"
              >
                {t("artifact.version")}
              </label>
              <select
                id={`artifact-version-${artifact.artifact_id}`}
                aria-label={t("artifact.version")}
                title={t("artifact.version")}
                value={selected.version}
                onChange={(event) => {
                  const version = Number(event.target.value);
                  const next = versions.find(
                    (item) => item.version === version,
                  );
                  if (next) setSelected(next);
                }}
                className="h-8 rounded-lg border border-line-strong bg-background px-2 text-xs text-foreground"
              >
                {versions.map((item) => (
                  <option
                    key={item.version}
                    value={item.version}
                  >
                    {t("artifact.versionBadge", { n: item.version })}
                  </option>
                ))}
              </select>
              {selected.version < latestVersion && (
                <button
                  type="button"
                  onClick={revertToSelected}
                  aria-label={t("artifact.revertTitle")}
                  title={t("artifact.revertTitle")}
                  className="inline-flex h-8 items-center gap-1.5 rounded-lg px-2 text-xs text-fg-muted hover:bg-hover hover:text-foreground"
                >
                  <RotateCcw className="size-3.5" />
                  <span className={LABEL}>{t("artifact.revert")}</span>
                </button>
              )}
            </>
          )}

          {DIVIDER}
          <button
            type="button"
            onClick={copyArtifact}
            aria-label={copyLabel}
            title={copyLabel}
            className={TOOL_BUTTON}
          >
            {copyState === "copied" ? (
              <Check className="size-3.5 text-success" />
            ) : (
              <Copy className="size-3.5" />
            )}
            <span className={LABEL}>{copyLabel}</span>
          </button>
          <a
            href={resolveArtifactUrl(selected.url)}
            download
            aria-label={t("artifact.downloadNamed", { title: selected.title })}
            title={t("artifact.download")}
            className={TOOL_BUTTON}
          >
            <Download className="size-3.5" />
            <span className={LABEL}>{t("artifact.download")}</span>
          </a>
          <button
            type="button"
            data-testid="artifact-fullscreen"
            onClick={() => setFull((v) => !v)}
            title={fullLabel}
            aria-label={fullLabel}
            className={TOOL_BUTTON}
          >
            {full ? (
              <Minimize2 className="size-3.5" />
            ) : (
              <Maximize2 className="size-3.5" />
            )}
          </button>
        </div>
      </div>

      <div className="min-h-0 flex-1">
        {mode === "source" ? (
          <SourceViewer artifact={selected} />
        ) : Viewer ? (
          // 换产物或换版本时整个查看器重来：排序、筛选、缩放这些状态属于上一份内容。
          <Viewer
            key={selected.url}
            artifact={selected}
          />
        ) : (
          <div className="p-8">
            <p className="text-sm text-fg-muted">
              {fa("fa.art.unsupported", {
                kind: selected.kind ?? fa("fa.kind.other"),
              })}
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
