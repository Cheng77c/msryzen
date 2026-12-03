"use client";

import { Thread } from "@/components/thread";
import { StreamProvider } from "@/providers/Stream";
import { ThreadProvider } from "@/providers/Thread";
import { ThreadActivityProvider } from "@/providers/ThreadActivity";
import { ArtifactProvider } from "@/components/thread/artifact";
import { Toaster } from "@/components/ui/sonner";
import { EngineReadyProvider } from "@/lib/engine-ready";
import React from "react";

export default function DemoPage(): React.ReactNode {
  return (
    <React.Suspense fallback={<div>Loading (layout)...</div>}>
      <Toaster />
      <EngineReadyProvider>
        <ThreadProvider>
          <StreamProvider>
            <ThreadActivityProvider>
              <ArtifactProvider>
                <Thread />
              </ArtifactProvider>
            </ThreadActivityProvider>
          </StreamProvider>
        </ThreadProvider>
      </EngineReadyProvider>
    </React.Suspense>
  );
}
