"use client";

import type { Dispatch, SetStateAction } from "react";
import { resolveBrowserApiBase } from "@/lib/backend-url";
import type { MsFileUploadPending } from "@/components/thread/ms-file-upload";

const CHUNK_SIZE = 5 * 1024 * 1024;
const DEMO_FILE_LIMIT = 2 * 1024 ** 3;
const controllers = new Map<string, { controller: AbortController; cancelUrl: string }>();
let counter = 0;

export function abortWorkspaceUpload(id: string) {
  const upload = controllers.get(id);
  if (!upload) return;
  upload.controller.abort();
  controllers.delete(id);
  void fetch(upload.cancelUrl, { method: "DELETE" }).catch(() => {});
}

export function uploadWorkspaceFiles(
  files: File[],
  options: {
    threadId: string | null;
    demoMode: boolean;
    setFiles: Dispatch<SetStateAction<MsFileUploadPending[]>>;
    limitMessage: string;
    sessionMessage: string;
  },
) {
  for (const file of files) {
    const id = `upload-${Date.now()}-${++counter}-${Math.random().toString(36).slice(2)}`;
    const update = (changes: Partial<MsFileUploadPending>) => options.setFiles((prev) =>
      prev.map((item) => item.id === id ? { ...item, ...changes } : item),
    );
    options.setFiles((prev) => [...prev, { id, filename: file.name, progress: 0, status: "uploading" }]);
    if (options.demoMode && (!options.threadId || file.size > DEMO_FILE_LIMIT)) {
      update({ status: "error", errorMessage: !options.threadId ? options.sessionMessage : options.limitMessage });
      continue;
    }
    const controller = new AbortController();
    const base = resolveBrowserApiBase();
    const endpoint = base ? `${base}/uploads` : "/api/upload";
    const cancelQuery = new URLSearchParams({ uploadId: id });
    if (options.threadId) cancelQuery.set("thread_id", options.threadId);
    const query = `?${cancelQuery}`;
    controllers.set(id, { controller, cancelUrl: `${endpoint}?${cancelQuery}` });
    void (async () => {
      try {
        const totalChunks = Math.max(1, Math.ceil(file.size / CHUNK_SIZE));
        for (let index = 0; index < totalChunks; index++) {
          const form = new FormData();
          form.append("file", file.slice(index * CHUNK_SIZE, (index + 1) * CHUNK_SIZE), file.name);
          form.append("filename", file.name);
          form.append("chunk", String(index));
          form.append("totalChunks", String(totalChunks));
          form.append("totalSize", String(file.size));
          form.append("uploadId", id);
          const response = await fetch(`${endpoint}${query}`, { method: "POST", body: form, signal: controller.signal });
          const body = await response.json();
          if (!response.ok) throw new Error(body.error || body.message || body.detail || `Upload failed (${response.status})`);
          if (index + 1 === totalChunks) {
            if (!body.path) throw new Error("Upload response did not include a file path.");
            update({ status: "done", path: body.path, filename: body.filename, progress: 100 });
          } else {
            update({ progress: Math.round((index + 1) / totalChunks * 100) });
          }
        }
      } catch (error) {
        if (!controller.signal.aborted) {
          update({ status: "error", errorMessage: error instanceof Error ? error.message : String(error) });
          void fetch(`${endpoint}?${cancelQuery}`, { method: "DELETE" }).catch(() => {});
        }
      } finally {
        controllers.delete(id);
      }
    })();
  }
}
