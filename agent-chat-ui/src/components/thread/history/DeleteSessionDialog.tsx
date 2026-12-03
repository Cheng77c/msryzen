"use client";

/**
 * 删除会话的确认框（E-P11）。先取删除预览，书面列出「将删除」与「将保留」；预览带阻断项时不能确认。
 * 预览与确认之间有时间差：确认时后端可能回 CHANGED_DURING_DELETE（或别的拒绝），这时给说明并提供「重新统计」。
 */
import type { Thread } from "@langchain/langgraph-sdk";
import { useCallback, useEffect, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { useT } from "@/i18n";
import { useSessionDeleteT, type SessionDeleteT } from "@/i18n/session-delete";
import {
  DeleteFailureError,
  fetchDeletionPreview,
  formatBytes,
  requestDelete,
  type DeleteFailure,
  type DeleteOutcome,
  type DeletionPreview,
} from "@/lib/session-delete";
import { failureText } from "./session-deletion";
import { displayThreadTitle } from "./projects";

const LIST_LIMIT = 5;
/** 删除请求的总时限：超时就当结果未知（之后真被删了，由进度查询和列表核对接手）。 */
export const DELETE_TIMEOUT_MS = 30000;

/** 每个阶段都记着它属于哪个会话：目标换了以后，旧目标留下的阶段不算数。 */
type Phase =
  | { kind: "loading"; forId: string | null }
  | { kind: "ready"; forId: string; preview: DeletionPreview }
  | { kind: "failed"; forId: string; failure: DeleteFailure; preview?: DeletionPreview };

/** 网络层失败（没有任何应答）：写成一个没有码的失败，界面显示「无法连接后端服务，结果未知」。 */
function networkFailure(err: unknown): DeleteFailure {
  return { status: 0, code: "NETWORK", message: err instanceof Error ? err.message : String(err), lines: [] };
}

function FailureBlock({ t, failure }: { t: SessionDeleteT; failure: DeleteFailure }) {
  const { heading, original } = failureText(t, failure);
  return (
    <div role="alert" data-testid="sd-failure" className="mt-3 rounded-[10px] bg-hover p-3 text-sm">
      <p className="text-foreground">{failure.code === "NETWORK" ? t("sd.err.network") : heading}</p>
      {original.length > 0 && (
        <>
          <p className="mt-2 text-xs text-fg-muted">{t("sd.err.originalLabel")}</p>
          <ul className="mt-1 flex flex-col gap-1 break-all text-xs text-fg-muted" data-testid="sd-failure-original">
            {original.map((line, i) => (
              <li key={i}>{line}</li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}

function PathList({ t, items }: { t: SessionDeleteT; items: string[] }) {
  const shown = items.slice(0, LIST_LIMIT);
  return (
    <ul className="mt-1 flex flex-col gap-0.5 break-all text-xs text-fg-muted">
      {shown.map((p, i) => (
        <li key={i}>{p}</li>
      ))}
      {items.length > shown.length && <li>{t("sd.will.more", { n: items.length - shown.length })}</li>}
    </ul>
  );
}

function PreviewBody({ t, p }: { t: SessionDeleteT; p: DeletionPreview }) {
  return (
    <div className="mt-3 flex flex-col gap-3 text-sm" data-testid="sd-preview">
      <section data-testid="sd-will-delete">
        <h3 className="font-medium text-foreground">{t("sd.will.title")}</h3>
        <ul className="mt-1 list-disc pl-5 text-fg-muted">
          <li>{t("sd.will.conversation")}</li>
          <li>{t("sd.will.activeJobsStop")}</li>
          <li>{t("sd.will.counts", { workflows: p.workflows, runs: p.runs, nodes: p.nodes })}</li>
          {p.autosearchRuns > 0 && <li>{t("sd.will.autosearch", { n: p.autosearchRuns })}</li>}
          {p.dirs.length > 0 && (
            <li>
              {t("sd.will.dirs", { n: p.dirs.length, size: formatBytes(p.totalBytes) })}
              <PathList t={t} items={p.dirs.map((d) => `${d.path}（${formatBytes(d.bytes)}）`)} />
            </li>
          )}
        </ul>
      </section>
      <section data-testid="sd-will-keep">
        <h3 className="font-medium text-foreground">{t("sd.keep.title")}</h3>
        <ul className="mt-1 list-disc pl-5 text-fg-muted">
          <li>{t("sd.keep.raw")}</li>
          <li>{t("sd.keep.releaseBackup")}</li>
          <li>{t("sd.keep.diskResidual")}</li>
          {p.sharedFiles.length > 0 && (
            <li>
              {t("sd.keep.shared", { n: p.sharedFiles.length })}
              <PathList
                t={t}
                items={p.sharedFiles.map(
                  (s) =>
                    s.path + (s.referencedBy.length ? t("sd.keep.sharedBy", { sessions: s.referencedBy.join("、") }) : ""),
                )}
              />
            </li>
          )}
          {p.skippedPaths.length > 0 && (
            <li>
              {t("sd.keep.skipped", { n: p.skippedPaths.length })}
              <PathList t={t} items={p.skippedPaths.map((s) => (s.reason ? `${s.path} · ${s.reason}` : s.path))} />
            </li>
          )}
        </ul>
      </section>
      {p.blockers.length > 0 && (
        <section role="alert" data-testid="sd-blockers" className="rounded-[10px] bg-hover p-3">
          <h3 className="font-medium text-foreground">{t("sd.blockers.title")}</h3>
          <p className="mt-1 text-fg-muted">{t("sd.blockers.intro")}</p>
          <ul className="mt-1 flex flex-col gap-1 break-all text-xs text-fg-muted">
            {p.blockers.map((b, i) => (
              <li key={i}>{b.lines.join(" ") || b.message || b.code}</li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

export function DeleteSessionDialog({
  thread,
  onClose,
  onDone,
  onBackground,
  onSubmitState,
  onCloseAutoFocus,
}: {
  thread: Thread | null;
  onClose: () => void;
  /** 200：已经删完。 */
  onDone: (thread: Thread, refused: string[]) => void;
  /** 202（或「已在删除中」）：转入后台，由侧栏显示进度。 */
  onBackground: (thread: Thread, stage: "stopping" | "cleaning" | "unknown", filesLeft: number) => void;
  /** 删除请求发出前后各通知一次：请求未应答期间，会话的「正在删除」是本次删除造成的。 */
  onSubmitState: (thread: Thread, submitting: boolean) => void;
  /** 关闭后接管焦点（把它还给触发处）。 */
  onCloseAutoFocus: (event: Event) => void;
}) {
  const t = useSessionDeleteT();
  const uiT = useT();
  const [phase, setPhase] = useState<Phase>({ kind: "loading", forId: null });
  const [submitting, setSubmitting] = useState(false);
  const id = thread?.thread_id ?? null;
  // 当前目标；请求回来时先核对它，目标已变的结果一律丢弃
  const targetRef = useRef<string | null>(id);
  targetRef.current = id;
  // 同步锁：state 要到下一次渲染才变，快速双击或键盘重复会在这之前再进来一次
  const submittingRef = useRef(false);
  // 卸载之后才到的应答不再调用宿主的 onDone / onBackground（它们闭包着旧会话的 ref）
  const mountedRef = useRef(false);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const load = useCallback(async () => {
    if (!id) return;
    setPhase({ kind: "loading", forId: id });
    try {
      const preview = await fetchDeletionPreview(id);
      if (targetRef.current === id) setPhase({ kind: "ready", forId: id, preview });
    } catch (err) {
      if (targetRef.current === id)
        setPhase({ kind: "failed", forId: id, failure: err instanceof DeleteFailureError ? err.failure : networkFailure(err) });
    }
  }, [id]);

  useEffect(() => {
    submittingRef.current = false;
    setSubmitting(false);
    void load();
  }, [load]);

  const confirm = async () => {
    if (submittingRef.current) return;
    if (!thread || phase.kind !== "ready" || phase.forId !== thread.thread_id || phase.preview.blockers.length > 0) return;
    const preview = phase.preview;
    const forId = thread.thread_id;
    submittingRef.current = true;
    setSubmitting(true);
    onSubmitState(thread, true);
    let outcome: DeleteOutcome;
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      outcome = await Promise.race([
        requestDelete(forId),
        new Promise<never>((_, reject) => {
          timer = setTimeout(() => reject(new Error("delete request timed out")), DELETE_TIMEOUT_MS);
        }),
      ]);
      clearTimeout(timer);
    } catch (err) {
      clearTimeout(timer);
      onSubmitState(thread, false);
      if (targetRef.current === forId) {
        setPhase({ kind: "failed", forId, failure: networkFailure(err), preview });
        submittingRef.current = false;
        setSubmitting(false);
      }
      return;
    }
    if (targetRef.current === forId) {
      submittingRef.current = false;
      setSubmitting(false);
    }
    if (!mountedRef.current) {
      onSubmitState(thread, false);
      return;
    }
    if (outcome.kind === "deleted") onDone(thread, outcome.refused);
    else if (outcome.kind === "background") onBackground(thread, outcome.stage, outcome.filesLeft);
    else if (outcome.failure.code === "ALREADY_DELETING") onBackground(thread, "unknown", 0);
    else if (targetRef.current === forId) setPhase({ kind: "failed", forId, failure: outcome.failure, preview });
    onSubmitState(thread, false);
  };

  // 阶段属于别的会话（目标刚换、新预览还没回来）时，当作「加载中」
  const own: Phase = phase.forId === id ? phase : { kind: "loading", forId: id };
  const ready = own.kind === "ready" ? own.preview : null;
  const canConfirm = !!ready && ready.blockers.length === 0 && !submitting;
  const gone = own.kind === "failed" && ["THREAD_DELETED", "THREAD_NOT_FOUND", "BAD_THREAD_ID", "INVALID_THREAD_ID"].includes(own.failure.code);
  const shownPreview = ready ?? (own.kind === "failed" ? own.preview : undefined);

  return (
    <Dialog open={!!thread} onOpenChange={(next) => !next && !submitting && onClose()}>
      <DialogContent onCloseAutoFocus={onCloseAutoFocus} className="h-fit max-h-[85vh] w-[min(36rem,94vw)] gap-1 overflow-y-auto p-5" data-testid="delete-session-dialog">
        <DialogTitle>{t("sd.dialog.title")}</DialogTitle>
        <DialogDescription>
          {thread
            ? t("sd.dialog.named", {
                name: displayThreadTitle(thread, uiT("chat.untitled")),
              })
            : ""}
        </DialogDescription>
        {own.kind === "loading" && (
          <p role="status" className="mt-3 text-sm text-fg-muted">
            {t("sd.dialog.loading")}
          </p>
        )}
        {shownPreview && <PreviewBody t={t} p={shownPreview} />}
        {own.kind === "failed" && <FailureBlock t={t} failure={own.failure} />}
        <div className="mt-4 flex justify-end gap-2">
          <Button variant="ghost" disabled={submitting} onClick={onClose} data-testid="sd-cancel">
            {gone ? t("sd.dialog.close") : t("sd.dialog.cancel")}
          </Button>
          {own.kind === "failed" && !gone && (
            <Button variant="outline" onClick={() => void load()} data-testid="sd-reload">
              {t("sd.dialog.reload")}
            </Button>
          )}
          {!gone && (
            <Button variant="destructive" disabled={!canConfirm} onClick={() => void confirm()} data-testid="sd-confirm">
              {submitting ? t("sd.dialog.confirming") : t("sd.dialog.confirm")}
            </Button>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
