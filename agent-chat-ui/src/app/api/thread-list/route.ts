// Lean thread list for the sidebar.
//
// Lives at /api/thread-list, NOT /api/threads: the catch-all proxy forwards
// POST /api/threads to the backend to CREATE a thread, and a route file there
// with only GET shadows it into a 405.
//
// The sidebar used `client.threads.search({limit: 100})` straight from the
// browser, and LangGraph's search returns each thread's FULL `values` — every
// message of every thread. Two threads from one agent session made that
// response 7.6 MB, and the browser spent long enough parsing it that the
// history list looked dead: entries appeared, clicking them did nothing for
// tens of seconds. The server-side fetch is fast (0.3 s on loopback); it is
// shipping and parsing the payload in the browser that hurts.
//
// The sidebar only renders `values.messages[0]` as the title, so that is all
// this returns. Everything else about the thread object is passed through.
//
// Paging is per project, not global: a single `limit: 100` search cut older
// threads off silently once the sidebar grouped them. So this first lists every
// thread id (ids and timestamps only — tiny), groups the ids by workspace, and
// fetches the lean rows for the newest `limit` of each group (or, with
// `?project=`, of that one group; `project=` empty is the ungrouped bucket).
// `totals` says how many each group really has, so the sidebar can offer
// "show more" instead of dropping the rest.
//
// The trimming used to happen HERE, after the backend had shipped everything:
// 35 MB for 100 threads, which the backend serialised on its one event loop and
// this route then parsed (2.6 s of loopback time, and every other request
// queued behind it). LangGraph's search takes `select` (columns) and `extract`
// (a path into a column), so the backend now returns only the columns and the
// one message that are used. A server too old to know `extract` answers 4xx and
// we ask the old way.
import { NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";
import { OWNED_THREADS_HEADER, parseOwnedThreadsHeader } from "@/lib/owned-threads";

const BACKEND = BACKEND_URL.replace("//localhost", "//127.0.0.1");

const OWNER_COOKIE = "demo_owner";

/** The browser's cookie, passed on to every backend call, and the cookie the backend issued (first visit). */
interface CookieJar {
  cookie: string | null;
  issued: string[];
}

const hasOwnerCookie = (cookie: string | null): boolean =>
  (cookie ?? "").split(";").some((part) => part.trim().startsWith(`${OWNER_COOKIE}=`));

/** fetch to the backend with the browser's cookie; remembers the Set-Cookie of a first visit. */
async function backendFetch(jar: CookieJar, url: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  if (jar.cookie) headers.set("cookie", jar.cookie);
  const res = await fetch(url, { ...init, headers });
  if (!jar.cookie && jar.issued.length === 0) jar.issued = res.headers?.getSetCookie?.() ?? [];
  return res;
}

function withIssuedCookies(res: NextResponse, jar: CookieJar): NextResponse {
  for (const value of jar.issued) res.headers.append("set-cookie", value);
  return res;
}

/** Columns the sidebar uses; `values` is deliberately absent (see above). */
const LIGHT_SELECT = ["thread_id", "created_at", "updated_at", "metadata", "status", "config", "interrupts"];

type Row = Record<string, unknown>;

interface DemoState {
  demoMode: boolean;
  exampleIds: Set<string>;
}

const collectExampleIds = (presets: unknown[]): Set<string> => {
  const ids = new Set<string>();
  for (const item of presets) {
    if (!item || typeof item !== "object") continue;
    const preset = item as { kind?: unknown; thread_id?: unknown };
    if (preset.kind === "example" && typeof preset.thread_id === "string" && preset.thread_id) {
      ids.add(preset.thread_id);
    }
  }
  return ids;
};

async function fetchDemoState(jar: CookieJar): Promise<DemoState> {
  try {
    const res = await backendFetch(jar, `${BACKEND}/demo-presets`, {
      headers: backendAuthHeaders(),
      cache: "no-store",
    });
    if (res.status === 503) return { demoMode: true, exampleIds: new Set() };
    if (!res.ok) return { demoMode: false, exampleIds: new Set() };
    const header = res.headers?.get?.("x-studio-demo");
    const data = (await res.json().catch(() => ({}))) as { presets?: unknown };
    const presets = Array.isArray(data.presets) ? data.presets : [];
    const demoMode = header === "1" || (header !== "0" && presets.length > 0);
    return { demoMode, exampleIds: collectExampleIds(presets) };
  } catch {
    return { demoMode: false, exampleIds: new Set() };
  }
}

function allowedThreadIds(demo: DemoState, ownedIds: Set<string>): Set<string> | null {
  if (!demo.demoMode) return null;
  return new Set([...ownedIds].filter((id) => !demo.exampleIds.has(id)));
}

function forwardedOwnedHeader(demo: DemoState, rawHeader: string | null): string | null {
  return demo.demoMode && rawHeader !== null ? rawHeader : null;
}

function shapePickedThreads(
  picked: Row[],
  extracted: boolean,
  workspaces: Record<string, string>,
): Row[] {
  return picked.map((t) => {
    let first: unknown[];
    if (extracted) {
      const one = (t.extracted as { first?: unknown } | undefined)?.first;
      first = one == null ? [] : [one];
    } else {
      const values = (t.values ?? {}) as { messages?: unknown[] };
      first = Array.isArray(values.messages) ? values.messages.slice(0, 1) : [];
    }
    return {
      thread_id: t.thread_id,
      created_at: t.created_at,
      updated_at: t.updated_at,
      metadata: t.metadata,
      status: t.status,
      config: t.config,
      interrupts: t.interrupts,
      values: { messages: first },
      workspace: workspaces[String(t.thread_id)] ?? null,
    };
  });
}

async function search(
  jar: CookieJar,
  body: Record<string, unknown>,
  ownedHeader: string | null = null,
): Promise<{ rows: Row[]; next: string | null }> {
  const headers: Record<string, string> = { ...backendAuthHeaders(), "content-type": "application/json" };
  if (ownedHeader !== null) headers[OWNED_THREADS_HEADER] = ownedHeader;
  const res = await backendFetch(jar, `${BACKEND}/threads/search`, {
    method: "POST",
    headers,
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new UpstreamError(res.status);
  return { rows: (await res.json()) as Row[], next: res.headers.get("x-pagination-next") };
}

class UpstreamError extends Error {
  constructor(readonly status: number) {
    super(`upstream ${status}`);
  }
}

async function getJson<T>(
  jar: CookieJar,
  path: string,
  fallback: T,
  ownedHeader: string | null = null,
): Promise<T> {
  try {
    const headers: Record<string, string> = { ...backendAuthHeaders() };
    if (ownedHeader !== null) headers[OWNED_THREADS_HEADER] = ownedHeader;
    const res = await backendFetch(jar, `${BACKEND}${path}`, { headers });
    return res.ok ? ((await res.json()) as T) : fallback;
  } catch {
    return fallback;
  }
}

export async function GET(req: Request) {
  const url = new URL(req.url);
  const assistantId = url.searchParams.get("assistantId") ?? "";
  const limit = Math.max(1, Number(url.searchParams.get("limit") ?? 10) || 10);
  const project = url.searchParams.get("project"); // null: every group; "": ungrouped
  // Match whichever metadata key the deployment uses to tag a thread's graph.
  const metadata = assistantId
    ? (assistantId.match(/^[0-9a-fA-F-]{36}$/)
        ? { assistant_id: assistantId }
        : { graph_id: assistantId })
    : {};
  const rawOwnedHeader = req.headers.get(OWNED_THREADS_HEADER);
  const ownedIds = parseOwnedThreadsHeader(rawOwnedHeader);
  const jar: CookieJar = { cookie: req.headers.get("cookie"), issued: [] };
  const demo = await fetchDemoState(jar);
  // A browser with the owner cookie is scoped by the backend (its own threads, plus any header
  // ones); the header set alone decides only when there is no cookie.
  const allowedOwned = demo.demoMode && hasOwnerCookie(jar.cookie) ? null : allowedThreadIds(demo, ownedIds);
  if (allowedOwned && allowedOwned.size === 0) {
    return withIssuedCookies(NextResponse.json({ threads: [], totals: {}, projects: [] }), jar);
  }
  const forwardedOwned = forwardedOwnedHeader(demo, rawOwnedHeader);
  const projects = await getJson<Array<{ path: string; added_at: string }>>(jar, "/projects", [], forwardedOwned);
  // thread_id → workspace path, for grouping the sidebar by project. Best effort: a backend
  // without the endpoint (or a failed call) just leaves every thread ungrouped.
  const workspaces = await getJson<Record<string, string>>(jar, "/thread-workspaces", {}, forwardedOwned);
  let picked: Row[];
  let extracted = true;
  const totals: Record<string, number> = {};
  try {
    // Every id, newest first, a page at a time (only two columns each).
    const ids: string[] = [];
    for (let offset = 0; ; ) {
      const page = await search(jar, {
        metadata,
        select: ["thread_id"],
        sort_by: "updated_at",
        sort_order: "desc",
        limit: 1000,
        offset,
      }, forwardedOwned);
      ids.push(...page.rows.map((r) => String(r.thread_id)));
      if (!page.next || page.rows.length === 0) break;
      offset = Number(page.next);
    }
    const visibleIds = allowedOwned ? ids.filter((id) => allowedOwned.has(id)) : ids;
    const byGroup = new Map<string, string[]>();
    for (const id of visibleIds) {
      const key = workspaces[id] ?? "";
      byGroup.set(key, [...(byGroup.get(key) ?? []), id]);
    }
    for (const [key, list] of byGroup) totals[key] = list.length;
    const want =
      project === null
        ? [...byGroup.values()].flatMap((list) => list.slice(0, limit))
        : (byGroup.get(project) ?? []).slice(0, limit);
    picked = [];
    if (want.length) {
      const rows = { metadata, ids: want, limit: want.length };
      try {
        picked = (
          await search(jar, { ...rows, select: LIGHT_SELECT, extract: { first: "values.messages[0]" } }, forwardedOwned)
        ).rows;
      } catch (e) {
        if (!(e instanceof UpstreamError) || e.status >= 500) throw e;
        extracted = false;
        picked = (await search(jar, rows, forwardedOwned)).rows;
      }
    }
  } catch (e) {
    if (e instanceof UpstreamError) {
      return withIssuedCookies(
        NextResponse.json({ error: "upstream_error", status: e.status }, { status: e.status }),
        jar,
      );
    }
    return NextResponse.json(
      { error: "proxy_upstream_unreachable", detail: String(e) },
      { status: 502 },
    );
  }
  // Keep only what the sidebar reads. `values` also carries
  // `llm_input_messages` — the model's own copy of the conversation, 2.9 MB on
  // a single agent session and never rendered anywhere. Whitelisting is the
  // right shape here: a denylist would grow a hole the next time the graph
  // state gains a field.
  const threads = shapePickedThreads(picked, extracted, workspaces);
  return withIssuedCookies(NextResponse.json({ threads, totals, projects }), jar);
}
