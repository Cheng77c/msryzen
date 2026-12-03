"use client";

import { FileText, ListOrdered, WrapText } from "lucide-react";
import { useMemo, useState } from "react";

import { EmptyState } from "@/components/ui/empty-state";
import { useT } from "@/i18n";
import { useFilesArtifactsT } from "@/i18n/files-artifacts";
import { cn } from "@/lib/utils";

import { MarkdownText } from "../../../markdown-text";
import { DataTable, formatCount } from "../../../messages/artifacts/viewers/DataTable";
import { JsonTree, tryParseJson } from "../../../messages/artifacts/viewers/JsonTree";
import { parseDelimited } from "../../../messages/artifacts/viewers/TableViewer";
import { TextLines } from "../../../messages/artifacts/viewers/TextLines";
import { useWorkspaceFile } from "../lib/useWorkspaceFile";
import { FILE_KIND_ICON, FILE_KIND_LABEL, fileKind } from "./file-kinds";
import { formatSize } from "./FileTree";

function basename(path: string): string {
  const parts = path.split(/[\\/]/).filter(Boolean);
  return parts[parts.length - 1] ?? path;
}

/** 只读表格。分隔符解析复用产物表格视图的那一份，不另写一个 CSV 解析器。 */
function PreviewTable({
  text,
  tabbed,
  partial,
}: {
  text: string;
  tabbed: boolean;
  partial: boolean;
}) {
  const rows = useMemo(
    () => parseDelimited(text, tabbed ? "\t" : ","),
    [text, tabbed],
  );
  const [headers = [], ...body] = rows;
  return (
    <DataTable
      headers={headers}
      rows={body}
      testId="files-preview-table"
      partial={partial}
    />
  );
}

function ToggleButton({
  pressed,
  onClick,
  label,
  children,
}: {
  pressed: boolean;
  onClick: () => void;
  label: string;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      aria-pressed={pressed}
      aria-label={label}
      title={label}
      onClick={onClick}
      className={cn(
        "inline-flex size-6 items-center justify-center rounded-md text-fg-subtle hover:bg-hover hover:text-foreground",
        pressed && "bg-selected text-foreground",
      )}
    >
      {children}
    </button>
  );
}

/**
 * 「文件」页签右侧的预览。按内容选显示方式：表格、Markdown、JSON 树、等宽文本；
 * 二进制只给类型与说明，读不了时说清原因。
 */
export function FilePreview({
  threadId,
  path,
  size,
  active,
}: {
  threadId: string | null;
  path: string | null;
  /** 树里已知的大小：二进制文件没有预览回包，大小只能从这里来。 */
  size?: number;
  active: boolean;
}) {
  const t = useT();
  const fa = useFilesArtifactsT();
  // 保活的标签在隐藏时必须自行停手：没显示就不拉文件。
  const { preview, binary, loading, error, errorStatus } = useWorkspaceFile(
    threadId,
    path,
    active,
  );
  const [lineNumbers, setLineNumbers] = useState(true);
  const [wrap, setWrap] = useState(false);

  const name = path ? basename(path) : "";
  const kind = fileKind(name);
  const KindIcon = FILE_KIND_ICON[kind];
  const text = preview?.text ?? "";

  const mode = useMemo(() => {
    if (!preview) return null;
    const firstLine = text.split("\n", 1)[0] ?? "";
    if (
      kind === "table" ||
      (firstLine.includes("\t") && firstLine.split("\t").length > 2)
    ) {
      return { type: "table" as const, tabbed: firstLine.includes("\t") };
    }
    if (kind === "markdown") return { type: "markdown" as const };
    if (kind === "json" || /^\s*[[{]/.test(text)) {
      const parsed = tryParseJson(text);
      if (parsed) return { type: "json" as const, value: parsed.value };
      if (kind === "json") return { type: "text" as const, notJson: true };
    }
    return { type: "text" as const, notJson: false };
  }, [preview, text, kind]);

  if (!path) {
    return (
      <EmptyState
        icon={<FileText className="size-5" strokeWidth={1.6} />}
        title={t("files.pickOne")}
      />
    );
  }
  if (binary) {
    return (
      <EmptyState
        icon={<KindIcon className="size-5" strokeWidth={1.6} />}
        title={t("files.binary")}
        hint={`${fa(FILE_KIND_LABEL[kind])}${size != null ? ` · ${formatSize(size)}` : ""}`}
        action={
          kind === "image" ? (
            <p className="text-xs leading-relaxed text-fg-subtle">
              {fa("fa.preview.imageHint")}
            </p>
          ) : undefined
        }
      />
    );
  }
  if (error) {
    const reason =
      errorStatus === 403
        ? fa("fa.err.outside")
        : errorStatus === 404
          ? fa("fa.err.missing")
          : t("files.readFailed", { error });
    return (
      <p
        role="alert"
        className="p-4 text-xs text-danger"
      >
        {reason}
      </p>
    );
  }
  if (loading || !preview || !mode) {
    return <p className="p-4 text-[12px] text-fg-muted">{t("files.loading")}</p>;
  }

  const shownLines = text === "" ? 0 : text.split("\n").length;
  const isText = mode.type === "text";

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex h-9 shrink-0 items-center gap-2 border-b border-line bg-card px-3 text-[11.5px] text-fg-subtle">
        <KindIcon
          aria-hidden
          className="size-3.5 shrink-0"
          strokeWidth={1.6}
        />
        <span className="truncate">
          {fa(FILE_KIND_LABEL[kind])} · {formatSize(preview.bytes)}
          {preview.truncated &&
            ` · ${fa("fa.preview.truncated", { n: formatCount(shownLines) })}`}
        </span>
        {isText && (
          <span className="ml-auto flex shrink-0 items-center gap-0.5">
            <ToggleButton
              pressed={lineNumbers}
              onClick={() => setLineNumbers((v) => !v)}
              label={fa("fa.preview.lineNumbers")}
            >
              <ListOrdered className="size-3.5" strokeWidth={1.6} />
            </ToggleButton>
            <ToggleButton
              pressed={wrap}
              onClick={() => setWrap((v) => !v)}
              label={fa("fa.preview.wrap")}
            >
              <WrapText className="size-3.5" strokeWidth={1.6} />
            </ToggleButton>
          </span>
        )}
      </div>
      <div
        // 换文件时内容区整个重来：表格的排序筛选、JSON 的展开状态不跨文件沿用。
        key={path}
        className={cn(
          "min-h-0 flex-1",
          mode.type !== "table" && "overflow-auto",
        )}
      >
        {mode.type === "table" ? (
          <PreviewTable
            text={text}
            tabbed={mode.tabbed}
            partial={preview.truncated}
          />
        ) : mode.type === "markdown" ? (
          <article className="px-6 py-5 text-foreground">
            <div className="mx-auto max-w-3xl">
              <MarkdownText>{text}</MarkdownText>
            </div>
          </article>
        ) : mode.type === "json" ? (
          <JsonTree value={mode.value} />
        ) : (
          <>
            {mode.notJson && (
              <p className="border-b border-line px-3 py-2 text-[11.5px] text-fg-muted">
                {fa("fa.preview.notJson")}
              </p>
            )}
            <TextLines
              text={text}
              lineNumbers={lineNumbers}
              wrap={wrap}
            />
          </>
        )}
      </div>
    </div>
  );
}
