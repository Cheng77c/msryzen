"use client";

import { useCallback, useState } from "react";

/**
 * 坞与聊天列之间那条分隔条的拖拽。分隔条在聊天列右侧，往左拖 = 坞变宽。
 *
 * 上下限**由外壳的宽度预算给**，不再是两个像素常量：往左拖到聊天列只剩
 * `--chat-min` 就停住（设计目标 2），所以拖动本身不可能把正文压到裁切。
 */
export function useDockSplitter(options: {
  /** 当前坞宽（像素，已被预算夹过）。 */
  width: number;
  minWidth: number;
  maxWidth: number;
  onResize: (nextPx: number) => void;
}): {
  isResizing: boolean;
  onMouseDown: (e: React.MouseEvent) => void;
} {
  const [isResizing, setIsResizing] = useState(false);
  const { width, minWidth, maxWidth, onResize } = options;

  const onMouseDown = useCallback(
    (e: React.MouseEvent) => {
      e.preventDefault();
      setIsResizing(true);
      const startX = e.clientX;
      const startWidth = width;

      const handleMove = (ev: MouseEvent) => {
        const delta = startX - ev.clientX;
        onResize(
          Math.max(minWidth, Math.min(maxWidth, startWidth + delta)),
        );
      };
      const handleUp = () => {
        setIsResizing(false);
        window.removeEventListener("mousemove", handleMove);
        window.removeEventListener("mouseup", handleUp);
      };
      window.addEventListener("mousemove", handleMove);
      window.addEventListener("mouseup", handleUp);
    },
    [width, minWidth, maxWidth, onResize],
  );

  return { isResizing, onMouseDown };
}
