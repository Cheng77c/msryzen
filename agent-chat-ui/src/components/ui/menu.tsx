"use client";

/**
 * 轻量菜单（弹出层）：给输入框的「+」菜单、审批下拉、对话「更多」菜单共用。
 *
 * 仓里没有 dropdown-menu 基元，为三处菜单引入一个依赖不划算；这里只做必要的事：
 * 触发按钮、挂到 body 的 fixed 浮层（祖先的 overflow 裁不到它，空间不够自动翻到另一侧）、
 * 键盘（上下 / Home / End 移动，Enter / 空格选择，Esc 关闭并把焦点还给触发按钮，Tab 关闭）、
 * 点击外部关闭。菜单项用 `menuitem` / `menuitemcheckbox` / `menuitemradio` 角色。
 *
 * 子菜单：`subviews` 里的每一项是一个整页视图；根菜单里 `MenuItem` 传 `submenu="键"` 就是一行
 * 「名称  当前值 ›」，选中后菜单内容换成该视图（顶部有「返回」，ArrowLeft 同效），选完一项照常关闭。
 * 用整页切换而不是侧边飞出层：飞出层挂在 body 上会被「点击外部关闭」当成外部，触屏上也难点。
 */
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useId,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";
import { Check, ChevronLeft, ChevronRight } from "lucide-react";

import { cn } from "@/lib/utils";

const MAX_HEIGHT = 480;
const ITEM_SELECTOR =
  '[role="menuitem"]:not([aria-disabled="true"]),[role="menuitemcheckbox"]:not([aria-disabled="true"]),[role="menuitemradio"]:not([aria-disabled="true"])';

const ITEM_CLASS = cn(
  "flex w-full items-start gap-3 rounded-[10px] px-2.5 py-2 text-left outline-none transition-colors",
  "hover:bg-hover focus-visible:bg-hover focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset",
);

const MenuContext = createContext<{
  close: () => void;
  openSub: (key: string) => void;
} | null>(null);

export interface MenuTriggerProps {
  ref: (el: HTMLButtonElement | null) => void;
  type: "button";
  "aria-haspopup": "menu";
  "aria-expanded": boolean;
  "aria-controls": string | undefined;
  onClick: () => void;
  onKeyDown: (event: ReactKeyboardEvent<HTMLButtonElement>) => void;
}

export function Menu({
  label,
  trigger,
  children,
  align = "start",
  className,
  testId,
  onOpenChange,
  subviews,
}: {
  /** 浮层的可读名称（aria-label）。 */
  label: string;
  /** 触发按钮：把收到的 props 原样铺到 <button> 上。 */
  trigger: (props: MenuTriggerProps, state: { open: boolean }) => ReactNode;
  children: ReactNode;
  align?: "start" | "end";
  className?: string;
  testId?: string;
  onOpenChange?: (open: boolean) => void;
  /** 子菜单视图，键对应根菜单里 `MenuItem` 的 `submenu`。 */
  subviews?: Record<string, { title: string; children: ReactNode }>;
}) {
  const [open, setOpenState] = useState(false);
  const [sub, setSub] = useState<string | null>(null);
  const [place, setPlace] = useState<CSSProperties>({});
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const popupRef = useRef<HTMLDivElement | null>(null);
  const focusLast = useRef(false);
  const skipFocus = useRef(false);
  const id = useId();

  const setOpen = useCallback(
    (next: boolean) => {
      if (!next) setSub(null);
      setOpenState(next);
      onOpenChange?.(next);
    },
    [onOpenChange],
  );
  const close = useCallback(() => setOpen(false), [setOpen]);

  const openMenu = useCallback(
    (fromKeyboardUp = false, quiet = false) => {
      const rect = triggerRef.current?.getBoundingClientRect();
      if (rect) {
        const above = rect.top - 8;
        const below = window.innerHeight - rect.bottom - 8;
        const up = above >= below;
        const room = up ? above : below;
        setPlace({
          ...(align === "end"
            ? { right: Math.max(8, window.innerWidth - rect.right) }
            : { left: Math.max(8, rect.left) }),
          maxHeight: Math.max(120, Math.min(MAX_HEIGHT, room)),
          ...(up
            ? { bottom: window.innerHeight - rect.top + 4 }
            : { top: rect.bottom + 4 }),
        });
      }
      focusLast.current = fromKeyboardUp;
      skipFocus.current = quiet;
      setOpen(true);
    },
    [align, setOpen],
  );

  // 打开后把焦点交给第一项（键盘向上打开则交给最后一项）；进出子菜单时同样交给新视图的第一项
  useEffect(() => {
    if (!open) return;
    if (skipFocus.current) {
      skipFocus.current = false;
      return;
    }
    const items = popupRef.current?.querySelectorAll<HTMLElement>(ITEM_SELECTOR);
    if (!items?.length) return;
    (focusLast.current ? items[items.length - 1] : items[0]).focus();
    focusLast.current = false;
  }, [open, sub]);

  useEffect(() => {
    if (!open) return;
    const onDown = (event: MouseEvent) => {
      const target = event.target as Node;
      if (
        !popupRef.current?.contains(target) &&
        !triggerRef.current?.contains(target)
      )
        close();
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        close();
        triggerRef.current?.focus();
      }
    };
    window.addEventListener("resize", close);
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("resize", close);
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open, close]);

  const onPopupKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    const items = Array.from(
      popupRef.current?.querySelectorAll<HTMLElement>(ITEM_SELECTOR) ?? [],
    );
    if (event.key === "Tab") {
      close();
      return;
    }
    if (event.key === "ArrowLeft" && sub) {
      event.preventDefault();
      setSub(null);
      return;
    }
    if (!items.length) return;
    const index = items.indexOf(document.activeElement as HTMLElement);
    let next = -1;
    if (event.key === "ArrowDown") next = (index + 1) % items.length;
    else if (event.key === "ArrowUp")
      next = (index - 1 + items.length) % items.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = items.length - 1;
    if (next < 0) return;
    event.preventDefault();
    items[next].focus();
  };

  const props: MenuTriggerProps = {
    ref: (el) => {
      triggerRef.current = el;
    },
    type: "button",
    "aria-haspopup": "menu",
    "aria-expanded": open,
    "aria-controls": open ? id : undefined,
    onClick: () => (open ? close() : openMenu()),
    onKeyDown: (event) => {
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        if (!open) openMenu(event.key === "ArrowUp");
      }
    },
  };

  return (
    <MenuContext.Provider value={{ close, openSub: setSub }}>
      {trigger(props, { open })}
      {open &&
        createPortal(
          <div
            ref={popupRef}
            id={id}
            role="menu"
            aria-label={label}
            data-testid={testId}
            style={{ position: "fixed", ...place }}
            onKeyDown={onPopupKeyDown}
            className={cn(
              "z-50 min-w-56 overflow-y-auto overscroll-contain rounded-2xl border border-line bg-popover p-1.5 text-sm text-popover-foreground shadow-[var(--shadow-float)]",
              "animate-in fade-in-0 zoom-in-95 duration-150 motion-reduce:animate-none",
              className,
            )}
          >
            {sub && subviews?.[sub] ? (
              <>
                <button
                  type="button"
                  role="menuitem"
                  tabIndex={-1}
                  data-testid="menu-back"
                  onClick={() => setSub(null)}
                  className={cn(ITEM_CLASS, "items-center font-medium")}
                >
                  <ChevronLeft
                    aria-hidden
                    className="size-4 shrink-0 text-fg-muted"
                  />
                  {subviews[sub].title}
                </button>
                <MenuSeparator />
                {subviews[sub].children}
              </>
            ) : (
              children
            )}
          </div>,
          document.body,
        )}
    </MenuContext.Provider>
  );
}

export function MenuLabel({ children }: { children: ReactNode }) {
  return (
    <div
      role="presentation"
      className="px-2.5 pt-1.5 pb-0.5 text-xs text-fg-subtle"
    >
      {children}
    </div>
  );
}

export function MenuSeparator() {
  return <div role="separator" className="mx-1 my-1.5 h-px bg-line" />;
}

export function MenuItem({
  icon,
  label,
  description,
  role = "menuitem",
  checked,
  disabled,
  keepOpen,
  onSelect,
  testId,
  title,
  value,
  submenu,
  badge,
  anchor,
}: {
  icon?: ReactNode;
  label: string;
  description?: string;
  role?: "menuitem" | "menuitemcheckbox" | "menuitemradio";
  /** menuitemcheckbox 画成开关，menuitemradio 画成对勾。 */
  checked?: boolean;
  disabled?: boolean;
  /** 选中后不关闭菜单（开关类可用）。 */
  keepOpen?: boolean;
  onSelect?: () => void;
  testId?: string;
  title?: string;
  /** 右侧的当前值文字。 */
  value?: string;
  /** 选中后进入 `Menu` 的同名子视图；行尾画「›」。 */
  submenu?: string;
  /** 右侧的小徽标（如运行数）。 */
  badge?: ReactNode;
  /** 引导教程的锚点（data-onboarding-id）。 */
  anchor?: string;
}) {
  const ctx = useContext(MenuContext);
  const select = () => {
    if (disabled) return;
    if (submenu) {
      ctx?.openSub(submenu);
      return;
    }
    onSelect?.();
    if (!keepOpen) ctx?.close();
  };
  const centered = !description;
  return (
    <button
      type="button"
      role={role}
      aria-checked={role === "menuitem" ? undefined : !!checked}
      aria-haspopup={submenu ? "menu" : undefined}
      aria-disabled={disabled || undefined}
      data-testid={testId}
      data-onboarding-id={anchor}
      title={title}
      tabIndex={-1}
      onClick={select}
      onKeyDown={(event) => {
        if (submenu && event.key === "ArrowRight") {
          event.preventDefault();
          select();
        }
      }}
      className={cn(
        ITEM_CLASS,
        centered && "items-center",
        disabled && "cursor-not-allowed opacity-50 hover:bg-transparent",
      )}
    >
      {icon && (
        <span
          aria-hidden
          className="flex size-5 shrink-0 items-center justify-center text-fg-muted"
        >
          {icon}
        </span>
      )}
      <span className="min-w-0 flex-1">
        <span className="block text-sm leading-6 text-foreground">{label}</span>
        {description && (
          <span className="block text-xs leading-4 text-fg-muted">
            {description}
          </span>
        )}
      </span>
      {badge}
      {value && (
        <span className="max-w-[9rem] truncate text-[13px] text-fg-subtle">
          {value}
        </span>
      )}
      {submenu && (
        <ChevronRight
          aria-hidden
          className="size-3.5 shrink-0 text-fg-subtle"
        />
      )}
      {role === "menuitemcheckbox" && (
        <span
          aria-hidden
          className={cn(
            "relative h-[18px] w-8 shrink-0 rounded-full transition-colors duration-150",
            checked ? "bg-primary" : "bg-line-strong",
          )}
        >
          <span
            className={cn(
              "absolute top-0.5 size-3.5 rounded-full bg-white transition-[left] duration-150",
              checked ? "left-4" : "left-0.5",
            )}
          />
        </span>
      )}
      {role === "menuitemradio" && (
        <Check
          aria-hidden
          className={cn(
            "size-4 shrink-0 text-foreground",
            checked ? "opacity-100" : "opacity-0",
          )}
        />
      )}
    </button>
  );
}
