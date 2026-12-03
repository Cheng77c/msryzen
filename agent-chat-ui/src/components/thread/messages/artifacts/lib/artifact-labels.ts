import {
  FileCode,
  FileImage,
  FileJson,
  FileSpreadsheet,
  FileText,
  Globe,
  type LucideIcon,
} from "lucide-react";

import type { Translator } from "@/i18n";
import type { ArtifactDescriptor } from "../ArtifactCard";

/** 产物图标：只用形状区分类型，颜色由调用处统一给弱化色。 */
export function artifactKindIcon(artifact: ArtifactDescriptor): LucideIcon {
  if (artifact.mime === "application/json") return FileJson;
  switch (artifact.kind) {
    case "table":
      return FileSpreadsheet;
    case "image":
      return FileImage;
    case "html":
    case "svg":
      return Globe;
    case "code":
      return FileCode;
    default:
      return FileText;
  }
}

/**
 * 产物的大小与类型标签。从 `ArtifactCard.tsx` 挪出来：面板头部的切换菜单也要用，
 * 留在卡片里会让卡片与面板头部互相引用。
 */
export function formatArtifactSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function artifactTypeLabel(artifact: ArtifactDescriptor, t: Translator): string {
  const extension = (() => {
    if (artifact.mime === "text/markdown") return "MD";
    if (artifact.mime === "text/tab-separated-values") return "TSV";
    if (artifact.mime === "text/csv") return "CSV";
    if (artifact.mime === "text/html") return "HTML";
    if (artifact.mime === "image/svg+xml") return "SVG";
    const subtype = artifact.mime?.split("/")[1]?.split("+")[0];
    return subtype?.toUpperCase() ?? null;
  })();
  const category =
    artifact.kind === "markdown" ||
    artifact.kind === "text" ||
    artifact.kind === "code"
      ? t("artifact.type.document")
      : artifact.kind === "table"
        ? t("artifact.type.table")
        : artifact.kind === "image"
          ? t("artifact.type.image")
          : artifact.kind === "html" || artifact.kind === "svg"
            ? t("artifact.type.interactive")
            : t("artifact.type.file");
  return extension ? `${category} · ${extension}` : category;
}
