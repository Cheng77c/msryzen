"use client";

import { FileTreeBrowser } from "./file-tree-browser";
export { abortWorkspaceUpload as abortMsUpload } from "@/lib/workspace-upload";

export interface MsFileUploadPending {
  id: string;
  filename: string;
  progress: number;
  status: "uploading" | "done" | "error";
  path?: string;
  errorMessage?: string;
}

interface MsFilePickerProps {
  onUploadStart: (pending: MsFileUploadPending) => void;
  onUploadProgress: (id: string, progress: number) => void;
  onUploadDone: (id: string, path: string, filename: string) => void;
  onUploadError: (id: string, message: string) => void;
  /** Silently register the directories of the picked paths as data directories, in one request. */
  onAddDataRoot: (paths: string[]) => Promise<void>;
  /** Per-thread workspace root — the picker opens here so file selection
   *  starts where the user's data actually lives, not at the system-wide
   *  TOPDOWN_BROWSE_DEFAULT fallback. */
  workspacePath?: string | null;
  /** 文件选择器是否打开（由输入框「+」菜单里的「添加文件」控制）。 */
  open: boolean;
  onClose: () => void;
}

let _counter = 0;
function msUploadId() {
  return `ms-upload-${Date.now()}-${++_counter}`;
}

/**
 * Mass-spec file picker: opens the in-app file tree; the folders of the picked local files are
 * registered as the project's data directories, and onUploadDone shows the file chips in the
 * composer as usual.
 *
 * Nothing is uploaded: the files stay where they are and are read in place (reading outside the
 * workspace needs no grant). The entry is "Add files" in the composer's "+" menu.
 */
export function MsFilePicker({
  onUploadStart,
  onUploadDone,
  onUploadError,
  onAddDataRoot,
  workspacePath,
  open,
  onClose,
}: MsFilePickerProps) {
  async function handleSelect(paths: string[]) {
    onClose();
    if (paths.length === 0) return;
    const files = paths.map((path) => ({
      id: msUploadId(),
      path,
      filename: path.split(/[\\/]/).pop() || path,
    }));
    for (const f of files) {
      onUploadStart({ id: f.id, filename: f.filename, progress: 0, status: "uploading" });
    }
    try {
      await onAddDataRoot(paths);
      for (const f of files) onUploadDone(f.id, f.path, f.filename);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      for (const f of files) onUploadError(f.id, message);
    }
  }

  if (!open) return null;
  return (
    <FileTreeBrowser
      mode="directory"
      onSelect={(path) => void handleSelect([path])}
      onCancel={onClose}
      initialPath={workspacePath}
    />
  );
}
