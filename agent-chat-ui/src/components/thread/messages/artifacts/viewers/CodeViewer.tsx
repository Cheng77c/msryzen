import { useMemo } from "react";

import type { ArtifactDescriptor } from "../ArtifactCard";
import { JsonTree, tryParseJson } from "./JsonTree";
import { TextLines } from "./TextLines";
import { useArtifactText } from "./useArtifactText";
import { ViewerError, ViewerLoading } from "./ViewerStatus";

/**
 * 代码类产物。JSON 显示成可折叠的树（原文在「源码」里）；其余按等宽文本带行号显示
 * ——以前它走 Markdown 渲染，一份 JSON 会被挤成一整段。
 */
export function CodeViewer({ artifact }: { artifact: ArtifactDescriptor }) {
  const { text, error } = useArtifactText(artifact);
  const json = useMemo(() => {
    if (text == null) return undefined;
    const looksJson =
      artifact.mime === "application/json" || /^\s*[[{]/.test(text);
    return looksJson ? tryParseJson(text) : undefined;
  }, [artifact.mime, text]);

  if (error) return <ViewerError error={error} />;
  if (text == null) return <ViewerLoading />;
  return (
    <div className="h-full overflow-auto">
      {json ? (
        <JsonTree value={json.value} />
      ) : (
        <TextLines
          text={text}
          lineNumbers
          wrap={false}
        />
      )}
    </div>
  );
}
