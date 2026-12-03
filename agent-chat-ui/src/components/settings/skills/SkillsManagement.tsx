// 设置 → 技能（设计稿 §3.3、§3.4）。**只读**：列出仓内的技能资料，点开看内容。
//
// 为什么没有编辑与回退：技能资料有第二个写者——agent 自己（新建、改说明、撤销
// 都是它的工具）。一个只读页顺手加写入，等于把写入治理塞进一个没有治理的地方。
// 首期只做「看得见、看得全、看得出被谁改过」：详情页的「最近变更」读的就是那些
// 写入留下的审计流水，让用户至少能回答「这张卡最近被改过吗」。
"use client";

import React, { useEffect, useState } from "react";

import { useSettingsSkillsT, type SettingsSkillsKey } from "@/i18n/settings-skills";
import { cn } from "@/lib/utils";

import {
  EmptyState,
  InvalidReason,
  SettingsPageFrame,
  StatusPill,
} from "../shared";

type Scope = "seed" | "global" | "workspace";

interface SkillRow {
  name: string;
  description: string;
  scope: Scope;
  /** false = 模型不会自己取用，用户点名才用。界面上说成「仅在指定时使用」。 */
  implicit: boolean;
}

/** 目录在、但没能载入的一张卡。没有说明也没有内容，只有名字和原因。 */
interface InvalidSkill {
  name: string;
  scope: Scope;
  reason: string;
}

interface SkillDetail extends SkillRow {
  body: string;
  compatibility: string | null;
  last_updated: string | null;
  sources: string[];
  /** 能载入、但不合规范的地方。 */
  problems: string[];
}

const ORIGIN_KEY: Record<Scope, SettingsSkillsKey> = {
  seed: "skills.origin.seed",
  global: "skills.origin.global",
  workspace: "skills.origin.workspace",
};

const CELL = "border-b border-border px-3 py-2 align-top";
const HEAD =
  "sticky top-0 z-10 border-b border-line bg-surface-2 px-3 py-2 text-[12px] font-medium whitespace-nowrap text-muted-foreground";

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return (await res.json()) as T;
}

// Skills ship with the package, so the list is the same in every thread.
export function SkillsManagement() {
  const t = useSettingsSkillsT();

  const [skills, setSkills] = useState<SkillRow[] | null>(null);
  const [invalid, setInvalid] = useState<InvalidSkill[]>([]);
  const [failed, setFailed] = useState(false);
  const [opened, setOpened] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setSkills(null);
    setFailed(false);
    getJson<{ skills: SkillRow[]; invalid?: InvalidSkill[] }>(
      "/api/skills",
    )
      .then((data) => {
        if (cancelled) return;
        setSkills(data.skills ?? []);
        setInvalid(data.invalid ?? []);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (opened) {
    return (
      <SettingsPageFrame title={t("skills.title")}>
        <SkillCard name={opened} onBack={() => setOpened(null)} />
      </SettingsPageFrame>
    );
  }

  const total = skills?.length ?? 0;
  return (
    <SettingsPageFrame
      title={t("skills.title")}
      // 数据没到就不报数：先显示「共 0 项」再跳成「共 26 项」，等于先说了一句
      // 假话（浏览器 e2e 第一次跑就撞上了这一幕）。
      toolbar={
        skills === null ? undefined : (
          <div
            data-testid="skills-counts"
            className="text-[13px] whitespace-nowrap text-muted-foreground tabular-nums"
          >
            {t("skills.counts", { total })}
            {invalid.length > 0 &&
              ` · ${t("skills.countsInvalid", { n: invalid.length })}`}
          </div>
        )
      }
    >
      <div className="min-h-0 flex-1 overflow-auto rounded-lg border border-border bg-card">
        {failed ? (
          <EmptyState>{t("skills.unavailable")}</EmptyState>
        ) : skills === null ? (
          <EmptyState>{t("skills.loading")}</EmptyState>
        ) : total === 0 && invalid.length === 0 ? (
          <EmptyState>{t("skills.empty")}</EmptyState>
        ) : (
          <table className="w-full min-w-[640px] border-separate border-spacing-0 text-left text-[13px] text-foreground">
            <thead>
              <tr>
                <th scope="col" className={HEAD}>{t("skills.column.name")}</th>
                <th scope="col" className={HEAD}>{t("skills.column.purpose")}</th>
                <th scope="col" className={HEAD}>{t("skills.column.origin")}</th>
                <th scope="col" className={HEAD}>{t("skills.column.status")}</th>
              </tr>
            </thead>
            <tbody>
              {/* 装不上的排最前：出错的东西不藏起来（§3.3）。 */}
              {invalid.map((s) => (
                <tr key={`invalid-${s.name}`} data-testid={`skill-row-${s.name}`}>
                  <td className={cn(CELL, "min-w-[180px] font-medium")}>{s.name}</td>
                  <td className={CELL}>—</td>
                  <td className={cn(CELL, "whitespace-nowrap")}>
                    {t(ORIGIN_KEY[s.scope])}
                  </td>
                  <td className={CELL}>
                    <StatusPill
                      status="invalid"
                      tone="error"
                      label={t("skills.status.invalid")}
                    />
                    <InvalidReason name={s.name} reason={s.reason} />
                  </td>
                </tr>
              ))}
              {skills.map((s) => (
                <tr
                  key={s.name}
                  data-testid={`skill-row-${s.name}`}
                  className="hover:bg-muted"
                >
                  <td className={cn(CELL, "min-w-[180px]")}>
                    <button
                      type="button"
                      data-testid={`skill-open-${s.name}`}
                      onClick={() => setOpened(s.name)}
                      className="text-left font-medium text-foreground underline-offset-4 hover:underline"
                    >
                      {s.name}
                    </button>
                  </td>
                  {/* 说明是写给模型看的，动辄一整段；列表里夹成两行，完整的
                      留在 title 上——技能选择器（line-clamp-1）也是这么办的。 */}
                  <td className={cn(CELL, "text-muted-foreground")}>
                    <div className="line-clamp-2" title={s.description}>
                      {s.description}
                    </div>
                  </td>
                  <td className={cn(CELL, "whitespace-nowrap")}>
                    {t(ORIGIN_KEY[s.scope])}
                  </td>
                  <td className={CELL}>
                    <div className="flex flex-wrap gap-1">
                      <StatusPill
                        status="available"
                        tone="ok"
                        label={t("skills.status.available")}
                      />
                      {!s.implicit && (
                        <StatusPill
                          status="on-request"
                          tone="off"
                          label={t("skills.status.onRequest")}
                        />
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </SettingsPageFrame>
  );
}

/** One card: what it is for, where it applies, and its body verbatim. */
function SkillCard({ name, onBack }: { name: string; onBack: () => void }) {
  const t = useSettingsSkillsT();
  const [detail, setDetail] = useState<SkillDetail | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setDetail(null);
    setFailed(false);
    getJson<SkillDetail>(
      `/api/skills/${encodeURIComponent(name)}`,
    )
      .then((data) => {
        if (!cancelled) setDetail(data);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
    };
  }, [name]);

  return (
    <div
      data-testid="skill-detail"
      className="flex min-h-0 flex-1 flex-col gap-3"
    >
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
        <button
          type="button"
          data-testid="skill-detail-back"
          onClick={onBack}
          className="rounded-lg border border-border px-2.5 py-1 text-[13px] text-muted-foreground hover:bg-muted"
        >
          {t("skills.detail.back")}
        </button>
        <span className="text-[14px] font-medium text-foreground">{name}</span>
        {detail && (
          <StatusPill
            status={detail.scope}
            tone="off"
            label={t(ORIGIN_KEY[detail.scope])}
          />
        )}
        {detail && detail.problems.length > 0 && (
          <StatusPill
            status="nonconforming"
            tone="warn"
            label={t("skills.status.nonconforming")}
          />
        )}
      </div>

      {failed ? (
        <EmptyState>{t("skills.detail.unavailable")}</EmptyState>
      ) : detail === null ? (
        <EmptyState>{t("skills.loading")}</EmptyState>
      ) : (
        <div className="min-h-0 flex-1 space-y-4 overflow-auto pr-1">
          <p className="text-[13px] text-foreground">{detail.description}</p>
          {/* 第二个写者要在界面上说明白：这页不能编辑，内容是 agent 在维护。 */}
          <p className="text-[12px] text-muted-foreground">
            {t("skills.detail.note")}
          </p>

          {detail.compatibility && (
            <Field label={t("skills.detail.compatibility")}>
              {detail.compatibility}
            </Field>
          )}
          {detail.last_updated && (
            <Field label={t("skills.detail.lastUpdated")}>
              {detail.last_updated}
            </Field>
          )}
          {detail.sources.length > 0 && (
            <Field label={t("skills.detail.sources")}>
              {detail.sources.join(" · ")}
            </Field>
          )}
          {detail.problems.length > 0 && (
            <Field label={t("skills.detail.problems")}>
              <ul className="list-disc space-y-0.5 pl-4">
                {detail.problems.map((p) => (
                  <li key={p}>{p}</li>
                ))}
              </ul>
            </Field>
          )}

          <Field label={t("skills.detail.content")}>
            <pre
              data-testid="skill-detail-body"
              className="rounded-lg border border-border bg-muted p-3 font-mono text-[12px] whitespace-pre-wrap"
            >
              {detail.body}
            </pre>
          </Field>
        </div>
      )}
    </div>
  );
}

function Field({
  label,
  children,
}: {
  label: string;
  children: React.ReactNode;
}) {
  // 用 div 不用 section：`section` + 标题是设置视图里「现在这页是什么」的锚点，
  // 页内的小节不该混进那个序列（shared/index.tsx 的 SettingsPageFrame 注释）。
  return (
    <div className="space-y-1">
      <h3 className="text-[12px] font-medium text-muted-foreground">{label}</h3>
      <div className="text-[13px] text-foreground">{children}</div>
    </div>
  );
}
