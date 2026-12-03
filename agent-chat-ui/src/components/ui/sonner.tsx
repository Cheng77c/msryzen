import { Toaster as Sonner, ToasterProps } from "sonner";

// 深色主题已取消（D97），这里必须写死 light：sonner 的 `theme="system"` 读的是
// 系统的 `prefers-color-scheme`，与应用自己的配色无关——实测在系统深色下 toast
// 底色变成 rgb(45, 6, 7)，而整个工作台仍是浅色羊皮纸，只有提示条是黑的。
// 原先那个值来自 next-themes 的 `useTheme()`，但全应用没有挂 ThemeProvider，
// 它永远回落到默认的 "system"。
const Toaster = ({ ...props }: ToasterProps) => {
  return (
    <Sonner
      theme="light"
      className="toaster group"
      closeButton
      toastOptions={{
        classNames: {
          toast:
            "group toast group-[.toaster]:bg-background group-[.toaster]:text-foreground group-[.toaster]:border-border group-[.toaster]:shadow-lg",
          description: "group-[.toast]:text-muted-foreground",
          actionButton:
            "group-[.toast]:bg-primary group-[.toast]:text-primary-foreground font-medium",
          cancelButton:
            "group-[.toast]:bg-muted group-[.toast]:text-muted-foreground font-medium",
          closeButton:
            "group-[.toast]:bg-background group-[.toast]:text-muted-foreground group-[.toast]:border-border group-[.toast]:hover:bg-muted",
        },
      }}
      {...props}
    />
  );
};

export { Toaster };
