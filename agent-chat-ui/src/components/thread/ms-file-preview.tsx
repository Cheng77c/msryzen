"use client";

import React from "react";
import { FlaskConical, X as XIcon, LoaderCircle, CheckCircle, AlertCircle } from "lucide-react";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { MsFileUploadPending, abortMsUpload } from "./ms-file-upload";

interface MsFilePreviewProps {
  file: MsFileUploadPending;
  onRemove: () => void;
  className?: string;
}

export const MsFilePreview: React.FC<MsFilePreviewProps> = ({
  file,
  onRemove,
  className,
}) => {
  const t = useT();
  const isUploading = file.status === "uploading";
  const isDone = file.status === "done";
  const isError = file.status === "error";

  return (
    <div
      className={cn(
        "relative flex items-center gap-2 rounded-md border px-3 py-2",
        isDone ? "border-[#a3c5a7] bg-[rgba(107,143,113,0.08)]" : isError ? "border-[rgba(181,51,51,0.25)] bg-[rgba(181,51,51,0.06)]" : "border-line bg-muted",
        className,
      )}
    >
      {isUploading ? (
        <LoaderCircle className="size-5 flex-shrink-0 animate-spin text-brand" />
      ) : isDone ? (
        <CheckCircle className="size-5 flex-shrink-0 text-green-600" />
      ) : isError ? (
        <AlertCircle className="size-5 flex-shrink-0 text-red-500" />
      ) : (
        <FlaskConical className="size-5 flex-shrink-0 text-fg-muted" />
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <span className="truncate text-sm font-medium text-secondary-foreground">
          {file.filename}
        </span>
        {isUploading && (
          <div className="mt-1 flex items-center gap-2">
            <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-line-strong">
              <div
                className="h-full rounded-full bg-brand transition-[width] duration-150"
                style={{ width: `${file.progress}%` }}
              />
            </div>
            <span className="text-xs text-fg-muted">{file.progress}%</span>
          </div>
        )}
        {isError && (
          <span className="text-xs text-red-600">{file.errorMessage || "Upload failed"}</span>
        )}
      </div>

      <button
        type="button"
        className="ml-1 flex-shrink-0 rounded-full bg-secondary p-1 text-fg-subtle hover:bg-line-strong hover:text-secondary-foreground"
        onClick={() => {
          if (isUploading) {
            abortMsUpload(file.id);
          }
          onRemove();
        }}
        aria-label={t("attach.removeFile")}
      >
        <XIcon className="h-3.5 w-3.5" />
      </button>
    </div>
  );
};
