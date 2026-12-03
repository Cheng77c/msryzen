import type { ArtifactDescriptor } from "../ArtifactCard";
import { DEFAULT_CSP, injectCsp } from "../lib/inject-csp";
import { resolveArtifactUrl } from "../lib/artifact-url";
import { useArtifactText } from "./useArtifactText";
import { ViewerError, ViewerLoading } from "./ViewerStatus";

export function HtmlViewer({ artifact }: { artifact: ArtifactDescriptor }) {
  const { text, error } = useArtifactText(artifact);
  if (error) return <ViewerError error={error} />;
  if (text == null) return <ViewerLoading />;
  if (artifact.provenance !== "tool") {
    if (artifact.kind === "svg") {
      return (
        <div className="flex h-full items-center justify-center overflow-auto p-6">
          <img
            src={resolveArtifactUrl(artifact.url)}
            alt={artifact.title}
            className="max-h-full max-w-full object-contain"
          />
        </div>
      );
    }
    return (
      <pre className="h-full overflow-auto p-6 font-mono text-xs leading-6 whitespace-pre-wrap text-foreground">
        {text}
      </pre>
    );
  }
  return (
    <iframe
      title={artifact.title}
      sandbox="allow-scripts allow-downloads"
      srcDoc={injectCsp(text, DEFAULT_CSP)}
      className="h-full w-full border-0"
    />
  );
}
