import { useEffect, useState } from "react";

import type { ArtifactDescriptor } from "../ArtifactCard";
import { resolveArtifactUrl } from "../lib/artifact-url";

export function useArtifactText(artifact: ArtifactDescriptor, enabled = true) {
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!enabled) {
      setText(null);
      setError(null);
      return;
    }
    const controller = new AbortController();
    setText(null);
    setError(null);
    fetch(resolveArtifactUrl(artifact.url), { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.text();
      })
      .then(setText)
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(String(reason));
      });
    return () => controller.abort();
  }, [artifact.url, enabled]);

  return { text, error };
}
