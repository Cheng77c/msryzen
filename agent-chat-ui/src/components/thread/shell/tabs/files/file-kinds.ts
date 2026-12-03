import {
  Activity,
  Dna,
  File,
  FileArchive,
  FileCode,
  FileImage,
  FileJson,
  FileSpreadsheet,
  FileText,
  ScrollText,
  type LucideIcon,
} from "lucide-react";

import type { FilesArtifactsKey } from "@/i18n/files-artifacts";

/**
 * 文件类型只决定图标与类型名；预览方式另按内容判断（见 `FilePreview`）——比如
 * pepXML 归「质谱数据」，但它是文本，照样能预览。
 */
export type FileKind =
  | "table"
  | "markdown"
  | "json"
  | "log"
  | "text"
  | "code"
  | "image"
  | "msdata"
  | "fasta"
  | "archive"
  | "pdf"
  | "other";

const BY_EXTENSION: Record<string, FileKind> = {};
const add = (kind: FileKind, extensions: string) => {
  for (const ext of extensions.split(" ")) BY_EXTENSION[ext] = kind;
};
add("table", "tsv csv tabular xlsx xls psmtsv");
add("markdown", "md markdown");
add("json", "json jsonl ndjson");
add("log", "log out err");
add("text", "txt params ini cfg conf toml yaml yml");
add("code", "py r sh bash js ts tsx jsx java c cpp h rs go pl rb ipynb html htm xml");
add("image", "png jpg jpeg gif svg webp bmp tif tiff");
add(
  "msdata",
  "mzml mzxml mgf raw wiff wiff2 d tdf ms1 ms2 mzid mzidentml pepxml protxml pin pout idxml featurexml consensusxml msalign feature mzmlb imzml blib msp speclib",
);
add("fasta", "fasta fa faa fas");
add("archive", "zip gz tgz tar bz2 xz 7z rar zst");
add("pdf", "pdf");

/** 按文件名判断类型；双段扩展名（`.mzML.gz`、`.tar.gz`）按最外层算压缩包。 */
export function fileKind(name: string): FileKind {
  const dot = name.lastIndexOf(".");
  if (dot <= 0) return "other";
  return BY_EXTENSION[name.slice(dot + 1).toLowerCase()] ?? "other";
}

export const FILE_KIND_ICON: Record<FileKind, LucideIcon> = {
  table: FileSpreadsheet,
  markdown: FileText,
  json: FileJson,
  log: ScrollText,
  text: FileText,
  code: FileCode,
  image: FileImage,
  msdata: Activity,
  fasta: Dna,
  archive: FileArchive,
  pdf: FileText,
  other: File,
};

export const FILE_KIND_LABEL: Record<FileKind, FilesArtifactsKey> = {
  table: "fa.kind.table",
  markdown: "fa.kind.markdown",
  json: "fa.kind.json",
  log: "fa.kind.log",
  text: "fa.kind.text",
  code: "fa.kind.code",
  image: "fa.kind.image",
  msdata: "fa.kind.msdata",
  fasta: "fa.kind.fasta",
  archive: "fa.kind.archive",
  pdf: "fa.kind.pdf",
  other: "fa.kind.other",
};
