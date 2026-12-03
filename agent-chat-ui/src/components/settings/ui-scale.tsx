// 界面缩放（设计目标 4）：同一份界面在 1366 的笔记本和 4K 200% 缩放的屏上观感
// 不一致，一半原因是尺寸写死成像素。尺寸改用 rem 之后，这里给用户一个档位去调
// `html { font-size }`，最小宽、正文上限、气泡宽度都跟着一起变。
"use client";

import { useEffect, useSyncExternalStore } from "react";

import { useViewportWidth } from "@/hooks/use-viewport";
import { useT } from "@/i18n";

/** 每台浏览器一份，不进 URL、不进 checkpoint。 */
export const UI_SCALE_STORAGE_KEY = "td.ui-scale";

/** 缩放落到 `html` 上之后派发一次，让按 rem 算的宽度预算重新量根字号。 */
export const UI_SCALE_EVENT = "td:ui-scale";

export const UI_SCALE_STEPS = ["87.5", "100", "112.5", "125"] as const;

export type UiScaleSetting = "auto" | (typeof UI_SCALE_STEPS)[number];

function isSetting(value: unknown): value is UiScaleSetting {
  return (
    value === "auto" ||
    (UI_SCALE_STEPS as readonly string[]).includes(value as string)
  );
}

/** 自动档：CSS 视口越宽，像素越"细"，字号跟着抬一档。 */
export function autoScalePercent(viewportWidth: number): number {
  return viewportWidth >= 2560 ? 112.5 : 100;
}

// 模块级的一份状态：设置弹窗与外壳都要读它，各自持一份 useState 会互相覆盖。
let current: UiScaleSetting = "auto";
let loaded = false;
const listeners = new Set<() => void>();

function notify() {
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** 首帧一律用 `auto`：服务端读不到 localStorage，初值不一致会造成 hydration 不匹配。 */
function loadOnce() {
  if (loaded || typeof window === "undefined") return;
  loaded = true;
  try {
    const raw = window.localStorage.getItem(UI_SCALE_STORAGE_KEY);
    if (isSetting(raw)) {
      current = raw;
      notify();
    }
  } catch {
    // 隐私模式 / 禁用存储：留在自动档即可。
  }
}

export function setUiScale(next: UiScaleSetting) {
  current = next;
  try {
    window.localStorage.setItem(UI_SCALE_STORAGE_KEY, next);
  } catch {
    // 存不下就只在本次会话生效。
  }
  notify();
}

export function useUiScale(): {
  setting: UiScaleSetting;
  /** 实际生效的百分比（自动档由视口宽决定）。 */
  percent: number;
  setSetting: (next: UiScaleSetting) => void;
} {
  const setting = useSyncExternalStore(
    subscribe,
    () => current,
    () => "auto" as UiScaleSetting,
  );
  const viewportWidth = useViewportWidth();
  useEffect(loadOnce, []);

  const percent =
    setting === "auto" ? autoScalePercent(viewportWidth) : Number(setting);

  // 幂等：两个使用者算出的是同一个百分比，谁先写都一样。
  useEffect(() => {
    document.documentElement.style.fontSize = `${percent}%`;
    window.dispatchEvent(new Event(UI_SCALE_EVENT));
  }, [percent]);

  return { setting, percent, setSetting: setUiScale };
}

/** 设置弹窗里的缩放下拉，挨着语言下拉。 */
export function UiScaleSelect({ inRow = false }: { inRow?: boolean }) {
  const t = useT();
  const { setting, percent, setSetting } = useUiScale();
  return (
    <div className="flex items-center gap-3">
      {!inRow && (
        <span className="text-[13px] font-medium text-foreground">
          {t("settings.uiScale")}
        </span>
      )}
      <select
        data-testid="ui-scale-select"
        aria-label={t("settings.uiScale")}
        className="h-8 rounded-md border border-line-strong bg-background px-2 text-[13px] text-foreground"
        value={setting}
        onChange={(event) => setSetting(event.target.value as UiScaleSetting)}
      >
        <option value="auto">
          {t("settings.uiScale.auto", { percent: String(percent) })}
        </option>
        {UI_SCALE_STEPS.map((step) => (
          <option
            key={step}
            value={step}
          >
            {step}%
          </option>
        ))}
      </select>
    </div>
  );
}
