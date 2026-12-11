"use client";

import { useLang } from "./index";

const zh = {
  empty: "暂无可显示的数据",
  emptyHint: "分析结果生成后，图表将显示在此处。",
  bar: "分类对比图",
  line: "趋势图",
  history: "搜索结果变化",
  loading: "正在加载图表",
  trial: "搜索次数",
  result: "鉴定数量",
  best: "当前最佳",
  deconvParams: "反卷积参数调整",
  searchParams: "搜索参数调整",
  pending: "等待本次搜索完成后显示结果。",
};
const en: Record<keyof typeof zh, string> = {
  empty: "No data to display",
  emptyHint: "The chart will appear when analysis results are available.",
  bar: "Category comparison",
  line: "Trend chart",
  history: "Search result history",
  loading: "Loading chart",
  trial: "Search trial",
  result: "Identifications",
  best: "Best so far",
  deconvParams: "Deconvolution parameters",
  searchParams: "Search parameters",
  pending: "Results will appear when this search completes.",
};
export function useChartsT() {
  const { lang } = useLang();
  return (key: keyof typeof zh) => (lang === "en" ? en : zh)[key];
}
