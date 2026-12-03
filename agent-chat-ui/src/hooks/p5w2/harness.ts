// Shared harness for the P5-W2 hook tests: a hook mounted on a fake server, with helpers that
// push it through the events of design table 2.4.
import { act, renderHook, waitFor } from "@testing-library/react";
import { expect } from "vitest";

import { useGraphDocSync } from "@/hooks/use-graph-doc-sync";
import { installed, type FakeServer } from "./fake-server";

export const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
export const settle = (ms = 30) => act(async () => { await sleep(ms); });

/** The server the last `mount` used: every cell checks that it never got a whole-document PUT. */
export let lastServer: FakeServer | null = null;
export function patchOnly() {
  expect(installed.server?.puts() ?? [], "a whole-document PUT on a backend that has PATCH").toHaveLength(0);
}

export async function mount(server: FakeServer, threadId: string | null = "t-1", install = true) {
  lastServer = server;
  if (install) server.install();
  let nudge = 0;
  const r = renderHook(({ id, n }: { id: string | null; n: number }) => useGraphDocSync(id, n), {
    initialProps: { id: threadId, n: 0 },
  });
  await waitFor(() => expect(r.result.current.loading).toBe(false));
  return {
    ...r,
    /** One poll tick now (the hook's `nudge`), then let it land. */
    async poll(id: string | null = threadId) {
      r.rerender({ id, n: ++nudge });
      await settle(40);
    },
    switchThread(id: string | null) {
      r.rerender({ id, n: nudge });
    },
    /** The debounce (100 ms) has run and the request has been answered. */
    async flushed(ms = 180) {
      await settle(ms);
    },
  };
}
