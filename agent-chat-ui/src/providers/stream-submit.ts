import { Checkpoint } from "@langchain/langgraph-sdk";

export type CheckpointOverride = Pick<
  Checkpoint,
  "checkpoint_id" | "checkpoint_ns"
> &
  Partial<Pick<Checkpoint, "checkpoint_map">>;

export type SubmitOptionsLike = {
  checkpoint?: CheckpointOverride | null;
};

export function normalizeCheckpointOverride(
  checkpoint: Checkpoint | CheckpointOverride | null | undefined,
): CheckpointOverride | null {
  if (!checkpoint) return null;
  if ("thread_id" in checkpoint) {
    const { thread_id: _threadId, ...rest } = checkpoint;
    return rest;
  }
  return checkpoint;
}

export function hasExplicitCheckpoint(
  options: SubmitOptionsLike | undefined,
): boolean {
  return (
    options != null &&
    Object.prototype.hasOwnProperty.call(options, "checkpoint")
  );
}

/**
 * 把界面语言写进本次运行的 `config.configurable.ui_lang`，后端据此钉住回复语言。
 * 调用方已给的 config / configurable 键原样保留；不改动传入的对象。
 */
export function withUiLang<T extends object>(
  options: T | undefined,
  uiLang: string,
): T & { config: { configurable: Record<string, unknown> } } {
  const config = ((options as { config?: unknown } | undefined)?.config ??
    {}) as { configurable?: Record<string, unknown> };
  return {
    ...(options ?? {}),
    config: {
      ...config,
      configurable: { ...(config.configurable ?? {}), ui_lang: uiLang },
    },
  } as T & { config: { configurable: Record<string, unknown> } };
}

type DisconnectMode = "cancel" | "continue";

/**
 * 让本次运行不随浏览器断开而取消：关标签页、刷新或断网后服务端照常跑完，重新打开
 * 页面再接上（见 `persistentRunStorage`）。SDK 只在 `streamResumable` 为真时才默认
 * `onDisconnect: "continue"`；审批 resume 等路径没带它，断开时服务端就以 interrupt
 * 取消了这一轮。调用方显式给的值原样保留；不改动传入的对象。
 */
export function withDurableRun<T extends object>(
  options: T | undefined,
): T & { streamResumable: boolean; onDisconnect: DisconnectMode } {
  const given = (options ?? {}) as {
    streamResumable?: boolean;
    onDisconnect?: DisconnectMode;
  };
  return {
    ...(options ?? {}),
    streamResumable: given.streamResumable ?? true,
    onDisconnect: given.onDisconnect ?? "continue",
  } as T & { streamResumable: boolean; onDisconnect: DisconnectMode };
}

export function applyPendingCheckpointOverride<T extends SubmitOptionsLike>(
  options: T | undefined,
  pendingCheckpoint: CheckpointOverride | null,
): T | undefined {
  if (!pendingCheckpoint || hasExplicitCheckpoint(options)) {
    return options;
  }

  return {
    ...(options ?? {}),
    checkpoint: pendingCheckpoint,
  } as T;
}
