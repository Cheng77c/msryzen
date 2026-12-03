import type { ArtifactDescriptor } from "../ArtifactCard";
import { useArtifactText } from "./useArtifactText";
import { ViewerError, ViewerLoading } from "./ViewerStatus";

export function SourceViewer({ artifact }: { artifact: ArtifactDescriptor }) {
  const isImage = artifact.kind === "image";
  const { text, error } = useArtifactText(artifact, !isImage);

  if (isImage) {
    return (
      <pre className="h-full overflow-auto bg-card p-6 font-mono text-xs leading-6 text-secondary-foreground">
        {JSON.stringify(artifact, null, 2)}
      </pre>
    );
  }
  if (error) return <ViewerError error={error} />;
  if (text == null) return <ViewerLoading />;
  return (
    <pre className="h-full overflow-auto bg-card p-6 font-mono text-xs leading-6 whitespace-pre-wrap text-foreground">
      {text}
    </pre>
  );
}
