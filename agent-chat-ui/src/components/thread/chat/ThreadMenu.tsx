"use client";

/**
 * 对话菜单（D33）。第一项也是目前唯一一项：清理本次对话的历史记录。
 *
 * **为什么在这里而不是设置里**：卡的 09-20 追加把二选一定成了线程菜单——设置
 * 正被 settings-shell 重构成独立全屏视图，两边同时改必撞车。
 *
 * **位置**：界面重构后从侧栏移到对话头右侧，按钮名称是「更多」；弹层用共享的
 * `components/ui/menu.tsx`（键盘上下移动、Esc 关闭并还焦点、点击外部关闭）。
 *
 * **为什么要二次确认**：`POST /threads/{id}/prune` 的 `keep_latest` 会删掉中间
 * checkpoint，`human.tsx` 的 `canEdit` 取自 `firstSeenState.parent_checkpoint`
 * ——清理之后较早的消息就再也改不了了。这件事不可撤销，所以对话框里明说。
 */
import { useState } from "react";
import { Ellipsis, Eraser } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import { Menu, MenuItem } from "@/components/ui/menu";
import { cn } from "@/lib/utils";
import { useM10bT } from "@/i18n/m10b";
import { resolveBrowserApiBase } from "@/lib/backend-url";

async function pruneThread(threadId: string): Promise<"ok" | "unsupported"> {
  const base = resolveBrowserApiBase() || "/api";
  const response = await fetch(
    `${base}/threads/${encodeURIComponent(threadId)}/prune`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      // `keep_latest` 只裁历史；`delete_all` 会把整段对话删掉，不从界面上给。
      body: JSON.stringify({ strategy: "keep_latest" }),
    },
  );
  // 501 = 这个部署没有 SQLite checkpoint（Standalone 走 Postgres）。不是错误，
  // 是这条端点在这里无事可做。
  if (response.status === 501) return "unsupported";
  if (!response.ok) throw new Error(`prune ${response.status}`);
  return "ok";
}

export function ThreadMenu({
  threadId,
  variant = "menu",
}: {
  threadId: string | null;
  /**
   * `menu`：对话头右侧的「更多」菜单；`row`：窄屏抽屉里直接摆出的一行按钮
   * （模态抽屉里再弹一层浮层，触屏上既难点又会被当成「点在抽屉外」而关掉抽屉）。
   */
  variant?: "menu" | "row";
}) {
  const t = useM10bT();
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);

  const confirm = async () => {
    if (!threadId) return;
    setBusy(true);
    try {
      const outcome = await pruneThread(threadId);
      toast.success(
        outcome === "unsupported"
          ? t("thread.pruneUnsupported")
          : t("thread.pruneDone"),
      );
      setConfirming(false);
    } catch {
      toast.error(t("thread.pruneFailed"));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="relative">
      {variant === "row" ? (
        <button
          type="button"
          data-testid="thread-menu-prune"
          disabled={!threadId}
          title={threadId ? undefined : t("thread.pruneNoThread")}
          onClick={() => setConfirming(true)}
          className="flex h-11 w-full items-center gap-2.5 rounded-[10px] px-2.5 text-sm text-foreground transition-colors outline-none hover:bg-hover focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset disabled:opacity-50 disabled:hover:bg-transparent"
        >
          <Eraser
            className="size-4"
            aria-hidden
          />
          {t("thread.prune")}
        </button>
      ) : (
        <Menu
          label={t("thread.menu")}
          align="end"
          trigger={(props, { open }) => (
            <Button
              {...props}
              variant="ghost"
              size="icon"
              className={cn("size-8", open && "bg-muted")}
              aria-label={t("thread.menu")}
              title={t("thread.menu")}
              data-testid="thread-menu"
            >
              <Ellipsis className="size-4 text-fg-muted" />
            </Button>
          )}
        >
          <MenuItem
            testId="thread-menu-prune"
            icon={
              <Eraser
                className="size-4"
                aria-hidden
              />
            }
            label={t("thread.prune")}
            // 没有线程就没有历史可清。按钮留着但禁用，比让它消失更好解释。
            disabled={!threadId}
            title={threadId ? undefined : t("thread.pruneNoThread")}
            onSelect={() => setConfirming(true)}
          />
        </Menu>
      )}

      <Dialog
        open={confirming}
        onOpenChange={(next) => !busy && setConfirming(next)}
      >
        <DialogContent className="max-w-md">
          <DialogTitle>{t("thread.pruneTitle")}</DialogTitle>
          <DialogDescription>{t("thread.pruneBody")}</DialogDescription>
          <div className="mt-4 flex justify-end gap-2">
            <Button
              variant="ghost"
              disabled={busy}
              onClick={() => setConfirming(false)}
            >
              {t("thread.pruneCancel")}
            </Button>
            <Button
              variant="destructive"
              disabled={busy}
              data-testid="thread-prune-confirm"
              onClick={() => void confirm()}
            >
              {busy ? t("thread.pruning") : t("thread.pruneConfirm")}
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}
