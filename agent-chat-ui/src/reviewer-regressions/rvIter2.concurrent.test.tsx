import { act, renderHook, waitFor } from '@testing-library/react';
import { Client } from '@langchain/langgraph-sdk';
import { useStream } from '@langchain/langgraph-sdk/react';
import { afterEach, expect, it, vi } from 'vitest';
import { useServerHistory } from '@/hooks/useServerHistory';
import { useStoppedHistory } from '@/hooks/useStoppedHistory';
import { useChatSubmit } from '@/components/thread/chat/useChatSubmit';

const holder = vi.hoisted(() => ({ current: null as any }));
vi.mock('@/providers/Stream', () => ({ useStreamContext: () => holder.current }));
vi.mock('@/providers/Thread', () => ({ useThreads: () => ({ surfaceThread: vi.fn() }) }));
vi.mock('@/i18n', () => ({ useT: () => (key: string) => key }));
vi.mock('sonner', () => ({ toast: { error: vi.fn() } }));

type Message = { id: string; type: 'human' | 'ai'; content: string };
const msg = (id: string): Message => ({ id, type: 'ai', content: id });
const snapshot = (id: string, messages: Message[]) => ({
  values: { messages }, next: [], tasks: [], metadata: {},
  checkpoint: { thread_id: 'same-thread', checkpoint_ns: '', checkpoint_id: id },
  parent_checkpoint: null, created_at: '2026-11-11T00:00:00Z',
});
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((ok) => { resolve = ok; });
  return { promise, resolve };
}
const args = () => ({ threadId: 'same-thread', workspaceReady: true, workspace: '/project', input: '',
  setInput: vi.fn(), contentBlocks: [], setContentBlocks: vi.fn(), msFiles: [], setMsFiles: vi.fn(),
  hiddenContext: null, setHiddenContext: vi.fn(), artifactContext: {}, resolvedApprovalMode: 'interactive' as const,
  hasUserSubmittedRef: { current: false } });
afterEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals(); });

async function scenario(bFirst: boolean) {
  const a = new Client({ apiUrl: 'http://127.0.0.1:1' });
  const b = new Client({ apiUrl: 'http://127.0.0.1:2' });
  const aEnd = deferred<any[]>();
  const bHead = deferred<any[]>();
  const stopA = deferred<Response>();
  const getA = vi.spyOn(a.threads, 'getHistory')
    .mockResolvedValueOnce([snapshot('a-initial', [msg('a-initial')])] as any)
    .mockImplementationOnce(() => aEnd.promise as any);
  const getB = vi.spyOn(b.threads, 'getHistory').mockImplementation(() => bHead.promise as any);
  const list = vi.spyOn(a.runs, 'list');
  const fetchMock = vi.fn().mockImplementation(() => stopA.promise);
  vi.stubGlobal('fetch', fetchMock);
  vi.spyOn(a.runs, 'stream').mockImplementation(((_id: string, _assistant: string, opts: any) =>
    (async function* () {
      yield { event: 'values', data: { messages: [msg('a-stream')] } };
      await new Promise<void>((resolve) => {
        if (opts.signal.aborted) resolve();
        else opts.signal.addEventListener('abort', () => resolve(), { once: true });
      });
      const error = new Error('aborted');
      error.name = 'AbortError';
      throw error;
    })() as any) as any);
  const h = renderHook(({ client }) => {
    const history = useServerHistory<any>(client, 'same-thread', 10);
    const stopped = useStoppedHistory(history, 'same-thread', client);
    const stream = useStream<any>({ client, assistantId: 'agent', threadId: 'same-thread',
      fetchStateHistory: { limit: 10 }, thread: history, onStop: stopped.onStop });
    holder.current = { ...stream, refreshHistory: stopped.refreshHistory };
    const chat = useChatSubmit(args() as any);
    return { history, stream, chat };
  }, { initialProps: { client: a } });
  await waitFor(() => expect(h.result.current.history.data?.[0].checkpoint.checkpoint_id).toBe('a-initial'));
  act(() => { void h.result.current.stream.submit(null); });
  await waitFor(() => expect(h.result.current.stream.messages.map((x: any) => x.id)).toEqual(['a-stream']));
  let cancel!: Promise<void>;
  act(() => { cancel = h.result.current.chat.handleCancel(); });
  await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
    '/api/threads/same-thread/stop',
    expect.objectContaining({ method: 'POST' }),
  ));
  expect(list).not.toHaveBeenCalled();
  h.rerender({ client: b });
  await waitFor(() => expect(getB).toHaveBeenCalledTimes(1));
  const bMessages = [msg('b-head')];
  if (bFirst) await act(async () => { bHead.resolve([snapshot('b-head', bMessages)]); await bHead.promise; });
  await act(async () => { stopA.resolve(new Response('{}', { status: 200 })); await stopA.promise; });
  await waitFor(() => expect(getA).toHaveBeenCalledTimes(2));
  if (!bFirst) await act(async () => { bHead.resolve([snapshot('b-head', bMessages)]); await bHead.promise; });
  const afterB = {
    loading: h.result.current.history.isLoading,
    checkpoint: h.result.current.history.data?.[0].checkpoint.checkpoint_id,
    messages: h.result.current.history.data?.[0].values.messages.map((m: Message) => m.id),
  };
  const visibleBeforeOldHead = h.result.current.stream.messages.map((m: any) => m.id);
  await act(async () => { aEnd.resolve([snapshot('a-final', [msg('a-final')])]); await cancel; });
  return { h, afterB, visibleBeforeOldHead };
}

it('旧后端延后刷新期间，新后端同名线程的历史仍须加载', async () => {
  const { afterB } = await scenario(false);
  expect(afterB).toEqual({ loading: false, checkpoint: 'b-head', messages: ['b-head'] });
});

it('旧后端暂停完成后，不能把旧 head 写入新后端的同名线程', async () => {
  const { h, afterB, visibleBeforeOldHead } = await scenario(true);
  expect(afterB).toEqual({ loading: false, checkpoint: 'b-head', messages: ['b-head'] });
  expect(h.result.current.history.data?.[0].checkpoint.checkpoint_id).toBe('b-head');
  expect(h.result.current.stream.messages.map((m: any) => m.id)).toEqual(visibleBeforeOldHead);
});

it('同名线程新后端独立加载对照', async () => {
  const a = new Client({ apiUrl: 'http://127.0.0.1:1' });
  const b = new Client({ apiUrl: 'http://127.0.0.1:2' });
  vi.spyOn(a.threads, 'getHistory').mockResolvedValue([snapshot('a', [msg('a')])] as any);
  const records = [msg('b')];
  vi.spyOn(b.threads, 'getHistory').mockResolvedValue([snapshot('b', records)] as any);
  const h = renderHook(({ client }) => useServerHistory<any>(client, 'same-thread', 10), { initialProps: { client: a } });
  await waitFor(() => expect(h.result.current.data?.[0].checkpoint.checkpoint_id).toBe('a'));
  h.rerender({ client: b });
  await waitFor(() => expect(h.result.current.data?.[0].checkpoint.checkpoint_id).toBe('b'));
  expect(h.result.current.data?.[0].values.messages.map((m: Message) => m.id)).toEqual(['b']);
});
