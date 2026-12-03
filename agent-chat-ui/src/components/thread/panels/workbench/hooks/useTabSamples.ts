// The version a graph's `samples` reference points at, read from the backend. The
// answer is tied to the reference it was asked for: a different reference (or an
// unmount) before it arrives drops it, so a tab never shows another tab's files.
"use client";

import { useEffect, useMemo, useState } from "react";

import { absoluteFile, enabledRows, getVersion, type ManifestVersion, type TabSamples } from "@/lib/sample-manifests";

export type TabSamplesState = {
  /** The version for the current reference, or null while it is being read or when it failed. */
  version: ManifestVersion | null;
  error: string | null;
  /** Absolute paths of the samples that take part in a run; empty until `version` is known. */
  files: string[];
};

const refKey = (ref: TabSamples | null) => (ref ? `${ref.manifest_id}\u0000${ref.version}` : "");

export function useTabSamples(ref: TabSamples | null, reloadKey = 0): TabSamplesState {
  const key = refKey(ref);
  const [loaded, setLoaded] = useState<{ key: string; version: ManifestVersion | null; error: string | null } | null>(null);

  useEffect(() => {
    if (!ref) return;
    let live = true;
    void getVersion(ref.manifest_id, ref.version).then((r) => {
      if (!live) return;
      setLoaded(r.ok ? { key, version: r.data, error: null } : { key, version: null, error: r.message });
    });
    return () => {
      live = false;
    };
    // the reference's identity is its key; `excluded` does not change the version read
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, reloadKey]);

  const current = loaded && loaded.key === key ? loaded : null;
  const excluded = ref?.excluded;
  const files = useMemo(
    () =>
      current?.version?.rows && excluded
        ? enabledRows(current.version.rows, excluded).map((r) => absoluteFile(r.file, current.version!.project_path))
        : [],
    [current, excluded],
  );
  return { version: current?.version ?? null, error: current?.error ?? null, files };
}
