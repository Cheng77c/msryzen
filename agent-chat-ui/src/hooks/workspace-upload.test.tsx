import { fireEvent, render, screen, waitFor, cleanup } from "@testing-library/react";
import { useState } from "react";
import { afterEach, expect, it, vi } from "vitest";

import { useFileUpload } from "./use-file-upload";
import { uploadWorkspaceFiles } from "@/lib/workspace-upload";
import type { MsFileUploadPending } from "@/components/thread/ms-file-upload";

function Harness() {
  const [files, setFiles] = useState<MsFileUploadPending[]>([]);
  const { dropRef, handlePaste } = useFileUpload({ onWorkspaceFiles: (selected) => {
    uploadWorkspaceFiles(selected, { threadId: "conversation-1", demoMode: true, setFiles,
      limitMessage: "File exceeds 2 GB", sessionMessage: "Start a session" });
  } });
  return <div ref={dropRef}>
    <textarea aria-label="input" onPaste={handlePaste} />
    {files.map((file) => <div key={file.id}>{file.filename}: {file.errorMessage ?? file.status}</div>)}
  </div>;
}

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it("drag and paste upload workspace files with the current conversation", async () => {
  const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ path: "/ws/uploads/a.fasta", filename: "a.fasta" }) });
  vi.stubGlobal("fetch", fetchMock);
  render(<Harness />);
  const file = new File(["abc"], "a.fasta");
  fireEvent.drop(window, { dataTransfer: { files: [file], types: ["Files"] } });
  fireEvent.paste(screen.getByRole("textbox"), { clipboardData: { items: [{ kind: "file", getAsFile: () => file }] } });
  await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
  for (const [url] of fetchMock.mock.calls) expect(String(url)).toContain("thread_id=conversation-1");
  expect(await screen.findAllByText("a.fasta: done")).toHaveLength(2);
});

it("rejects files above the demo limit before issuing a request", async () => {
  const fetchMock = vi.fn();
  vi.stubGlobal("fetch", fetchMock);
  render(<Harness />);
  const file = new File(["x"], "large.fasta");
  Object.defineProperty(file, "size", { value: 2 * 1024 ** 3 + 1 });
  fireEvent.drop(window, { dataTransfer: { files: [file], types: ["Files"] } });
  expect(await screen.findByText("large.fasta: File exceeds 2 GB")).toBeInTheDocument();
  expect(fetchMock).not.toHaveBeenCalled();
});

it("cancels an upload when a request fails", async () => {
  const fetchMock = vi.fn().mockRejectedValueOnce(new Error("network unavailable"))
    .mockResolvedValueOnce({ ok: true });
  vi.stubGlobal("fetch", fetchMock);
  render(<Harness />);
  const file = new File(["abc"], "a.fasta");
  fireEvent.drop(window, { dataTransfer: { files: [file], types: ["Files"] } });
  expect(await screen.findByText("a.fasta: network unavailable")).toBeInTheDocument();
  await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
  expect(fetchMock.mock.calls[1][1]).toMatchObject({ method: "DELETE" });
  expect(String(fetchMock.mock.calls[1][0])).toContain("uploadId=");
});
