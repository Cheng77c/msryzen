import type { Metadata } from "next";
import "./globals.css";
import React from "react";
import { NuqsAdapter } from "nuqs/adapters/next/app";
import { LangProvider } from "@/i18n";
import { DEFAULT_LANG } from "@/i18n/config";
import { THEME_BOOT_SCRIPT } from "@/lib/theme";
import { DesktopChrome } from "@/components/thread/shell/DesktopTitleBar";

export const metadata: Metadata = {
  title: "MSRyzen",
  description: "MSRyzen Proteomics Agent",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    // 首帧使用构建默认语言；LangProvider 挂载后应用保存的用户选择。
    <html
      lang={DEFAULT_LANG === "zh" ? "zh-CN" : "en"}
      suppressHydrationWarning
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_BOOT_SCRIPT }} />
      </head>
      <body suppressHydrationWarning>
        <LangProvider>
          <DesktopChrome />
          <NuqsAdapter>{children}</NuqsAdapter>
        </LangProvider>
      </body>
    </html>
  );
}
