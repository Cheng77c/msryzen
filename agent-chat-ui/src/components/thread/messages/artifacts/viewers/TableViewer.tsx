import { useMemo } from "react";

import type { ArtifactDescriptor } from "../ArtifactCard";
import { DataTable } from "./DataTable";
import { useArtifactText } from "./useArtifactText";
import { ViewerError, ViewerLoading } from "./ViewerStatus";

export { num } from "./DataTable";

export function parseDelimited(text: string, delimiter: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (char === '"') {
      if (quoted && text[index + 1] === '"') {
        field += '"';
        index += 1;
      } else {
        quoted = !quoted;
      }
    } else if (char === delimiter && !quoted) {
      row.push(field);
      field = "";
    } else if ((char === "\n" || char === "\r") && !quoted) {
      if (char === "\r" && text[index + 1] === "\n") index += 1;
      row.push(field);
      if (row.some((value) => value !== "")) rows.push(row);
      row = [];
      field = "";
    } else {
      field += char;
    }
  }
  row.push(field);
  if (row.some((value) => value !== "")) rows.push(row);
  return rows;
}

export function TableViewer({ artifact }: { artifact: ArtifactDescriptor }) {
  const { text, error } = useArtifactText(artifact);
  const parsed = useMemo(() => {
    if (text == null)
      return { headers: [] as string[], rows: [] as string[][] };
    const delimiter =
      artifact.mime === "text/tab-separated-values" ||
      text.split(/\r?\n/, 1)[0].includes("\t")
        ? "\t"
        : ",";
    const [headers = [], ...rows] = parseDelimited(text, delimiter);
    return { headers, rows };
  }, [artifact.mime, text]);

  if (error) return <ViewerError error={error} />;
  if (text == null) return <ViewerLoading />;
  return (
    <DataTable
      headers={parsed.headers}
      rows={parsed.rows}
    />
  );
}
