"use client";

import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";

import { en } from "./en";
import { zh, type TranslationKey } from "./zh";
import { DEFAULT_LANG, isLang, type Lang } from "./config";

export type { TranslationKey };
// eslint-disable-next-line react-refresh/only-export-components -- The default is shared with server rendering.
export { DEFAULT_LANG } from "./config";
export { isLang } from "./config";
export type { Lang } from "./config";

/** `localStorage` 键。每台浏览器一份，不进 URL、不进 checkpoint。 */
export const LANG_STORAGE_KEY = "td.lang";

const DICTS: Record<Lang, Record<string, string>> = { zh, en };

/**
 * `{name}` 占位替换，外加一个最小的单复数机制（B26：页眉曾写成 "1 steps"）。
 *
 *   `{name}`              → 参数值
 *   `{name|step|steps}`   → 该参数等于 1 时取前一个词，否则取后一个
 *
 * 复数形只写进 `en.ts`。中文词典里一个 `|` 都没有，所以中文文案走的还是原来那条
 * 分支，一个字都不会变；两边键集合也不动，`drift.test.ts` 因此不受影响。
 * 计数不是数字时（审批卡传的是「≥3」这类标签）按复数处理——英文里那才是自然读法。
 * 没给到的占位原样留着，方便一眼看出漏了哪个参数。
 */
export function interpolate(
  template: string,
  params?: Record<string, string | number>,
): string {
  if (!params) return template;
  return template.replace(
    /\{(\w+)(?:\|([^{}|]*)\|([^{}|]*))?\}/g,
    (whole, name: string, one?: string, other?: string) => {
      if (!(name in params)) return whole;
      if (one === undefined) return String(params[name]);
      return Number(params[name]) === 1 ? one : (other as string);
    },
  );
}

/**
 * 这个键在词典里有没有。给「后端给的稳定 id 换成显示名」这类场合用：认识就翻，
 * 不认识就把 id 原样显示，而不是显出一个键名或空白。
 */
export function isTranslationKey(value: string): value is TranslationKey {
  return Object.prototype.hasOwnProperty.call(zh, value);
}

/** 纯函数版翻译：给不在 React 树里的地方（测试、模块级工具）用。 */
export function translate(
  lang: Lang,
  key: TranslationKey,
  params?: Record<string, string | number>,
): string {
  const table = DICTS[lang] ?? DICTS[DEFAULT_LANG];
  // 缺译文回落到默认语言；再缺就把键本身显出来，避免显示空白。
  const text = table[key] ?? DICTS[DEFAULT_LANG][key] ?? key;
  return interpolate(text, params);
}

export type Translator = (
  key: TranslationKey,
  params?: Record<string, string | number>,
) => string;

type LangContextValue = {
  lang: Lang;
  setLang: (next: Lang) => void;
  t: Translator;
};

/**
 * Provider 之外也能用：默认值与构建配置一致，未配置时仍为中文。
 */
const LangContext = createContext<LangContextValue>({
  lang: DEFAULT_LANG,
  setLang: () => {},
  t: (key, params) => translate(DEFAULT_LANG, key, params),
});

export function LangProvider({ children }: { children: React.ReactNode }) {
  // 首帧使用构建默认语言，挂载后再读取 localStorage，保持服务端与客户端初值一致。
  const [lang, setLangState] = useState<Lang>(DEFAULT_LANG);

  useEffect(() => {
    try {
      const stored = window.localStorage.getItem(LANG_STORAGE_KEY);
      if (isLang(stored)) setLangState(stored);
    } catch {
      // 隐私模式 / 禁用存储：留在默认语言即可。
    }
  }, []);

  useEffect(() => {
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  }, [lang]);

  const setLang = useCallback((next: Lang) => {
    setLangState(next);
    try {
      window.localStorage.setItem(LANG_STORAGE_KEY, next);
    } catch {
      // 存不下就只在本次会话生效。
    }
  }, []);

  const value = useMemo<LangContextValue>(
    () => ({
      lang,
      setLang,
      t: (key, params) => translate(lang, key, params),
    }),
    [lang, setLang],
  );

  return <LangContext.Provider value={value}>{children}</LangContext.Provider>;
}

export function useLang(): LangContextValue {
  return useContext(LangContext);
}

/** 组件里取翻译函数：`const t = useT();` 然后 `t("some.key")`。 */
export function useT(): Translator {
  return useContext(LangContext).t;
}
