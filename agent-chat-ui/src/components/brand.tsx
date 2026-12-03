"use client";

/**
 * 与 desktop/build/icon.svg 同一图形：近白圆角底、细线谱峰（石墨线 + 一根深橄榄绿基峰）。
 * 默认用简化版（粗线、5 峰），适合侧栏、标题栏这类 ≤24px 的位置；`detail` 用精细版（13 峰），
 * 用于欢迎页那样 ≥40px 的大尺寸。
 */
export function MsryzenMark({
  className,
  detail = false,
}: {
  className?: string;
  detail?: boolean;
}) {
  return (
    <svg
      viewBox="0 0 256 256"
      className={className}
      aria-hidden="true"
      fill="none"
      strokeLinecap="round"
    >
      <rect width="256" height="256" rx="56" fill="#fbfbfa" />
      <rect x=".75" y=".75" width="254.5" height="254.5" rx="55.25" stroke="#d6d8d6" strokeWidth="1.5" />
      {detail ? (
        <>
      <path d="M44 196V162" stroke="#25282c" strokeWidth="3.5" />
      <path d="M58 196V144" stroke="#25282c" strokeWidth="3" />
      <path d="M72 196V168" stroke="#25282c" strokeWidth="3" />
      <path d="M88 196V120" stroke="#25282c" strokeWidth="4" />
      <path d="M100 196V152" stroke="#25282c" strokeWidth="3" />
      <path d="M114 196V100" stroke="#25282c" strokeWidth="4" />
      <path d="M126 196V138" stroke="#25282c" strokeWidth="3" />
      <path d="M140 196V46" stroke="#5d6b34" strokeWidth="5.5" />
      <path d="M154 196V126" stroke="#25282c" strokeWidth="3.5" />
      <path d="M168 196V92" stroke="#25282c" strokeWidth="4" />
      <path d="M180 196V156" stroke="#25282c" strokeWidth="3" />
      <path d="M194 196V132" stroke="#25282c" strokeWidth="3.5" />
      <path d="M208 196V166" stroke="#25282c" strokeWidth="3" />
      <path d="M220 196V150" stroke="#25282c" strokeWidth="3" />
          <path d="M34 196H226" stroke="#25282c" strokeWidth="1.5" strokeOpacity=".55" />
        </>
      ) : (
        <>
      <path d="M52 196V148" stroke="#25282c" strokeWidth="15" />
      <path d="M90 196V104" stroke="#25282c" strokeWidth="15" />
      <path d="M128 196V56" stroke="#5d6b34" strokeWidth="15" />
      <path d="M166 196V112" stroke="#25282c" strokeWidth="15" />
      <path d="M204 196V156" stroke="#25282c" strokeWidth="15" />
          <path d="M36 196H220" stroke="#25282c" strokeWidth="6" strokeOpacity=".6" />
        </>
      )}
    </svg>
  );
}
