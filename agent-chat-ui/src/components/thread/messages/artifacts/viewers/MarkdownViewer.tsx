import { MarkdownText } from "../../../markdown-text";
import type { ArtifactDescriptor } from "../ArtifactCard";
import { useArtifactText } from "./useArtifactText";
import { ViewerError, ViewerLoading } from "./ViewerStatus";

export function MarkdownViewer({ artifact }: { artifact: ArtifactDescriptor }) {
  const { text, error } = useArtifactText(artifact);
  if (error) return <ViewerError error={error} />;
  if (text == null) return <ViewerLoading />;
  return (
    <article className="h-full overflow-auto px-8 py-7 text-foreground">
      <div className="mx-auto max-w-4xl">
        <MarkdownText>{text}</MarkdownText>
      </div>
    </article>
  );
}
