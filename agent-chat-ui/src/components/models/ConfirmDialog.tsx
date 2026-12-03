"use client";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import { useModelsT } from "@/i18n/models";

/** 应用内确认对话框（不用 window.confirm）。 */
export function ConfirmDialog({
  messages,
  onConfirm,
  onCancel,
}: {
  messages: string[];
  onConfirm: () => void;
  onCancel: () => void;
}) {
  const t = useModelsT();
  return (
    <Dialog
      open
      onOpenChange={(open) => !open && onCancel()}
    >
      <DialogContent className="h-fit w-[min(26rem,92vw)] gap-3 p-5">
        <DialogTitle>{t("confirm")}</DialogTitle>
        <DialogDescription asChild>
          <div className="space-y-1">
            {messages.map((message) => (
              <p key={message}>{message}</p>
            ))}
          </div>
        </DialogDescription>
        <div className="flex justify-end gap-2">
          <Button
            variant="outline"
            onClick={onCancel}
          >
            {t("cancel")}
          </Button>
          <Button onClick={onConfirm}>{t("confirm")}</Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
