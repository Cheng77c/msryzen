/**
 * The CUSTOM event bus.
 *
 * The backend's `_emit()` puts `{event: "<name>", ...}` on the run's custom
 * stream — 37 call sites today, `plan_updated` among them. Everything that was
 * not a UI message used to be dropped on the floor by `Stream.tsx`'s
 * `onCustomEvent` (m10-0 §6.1, verified still true). This file is the other
 * end of that wire: one `Map<name, Set<handler>>`, no library, no React state.
 *
 * Deliberately not a React context. Events arrive from the SDK's callback,
 * which lives outside the React tree, and a panel subscribing to one must not
 * make the stream provider re-render. The full AG-UI event union and the
 * collapsing of the seven `JSON.parse` sites stay with m10-b (M10 §6.2); this
 * is only the dispatch layer `update_plan` needs to reach a page at all.
 */
import { useEffect, useRef } from "react";

/** One backend event. `event` is the name; everything else is its payload. */
export type CustomEventPayload = { event: string; [key: string]: unknown };

type Handler = (event: CustomEventPayload) => void;

const handlers = new Map<string, Set<Handler>>();

/** Is this one of the backend's `{event, ...}` payloads? */
export function isCustomEvent(value: unknown): value is CustomEventPayload {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as { event?: unknown }).event === "string"
  );
}

/** Deliver one event to everyone listening for its name. */
export function emitCustomEvent(event: CustomEventPayload): void {
  // Snapshot before iterating: a handler may unsubscribe itself (or another)
  // while it runs, and mutating the live Set mid-iteration skips subscribers.
  for (const handler of [...(handlers.get(event.event) ?? [])]) {
    try {
      handler(event);
    } catch (error) {
      // One bad subscriber must not swallow the event for the others, and must
      // never propagate into the SDK's stream callback.
      console.error(`custom-event handler for "${event.event}" threw`, error);
    }
  }
}

/** Subscribe from outside React. Returns the unsubscribe. */
export function subscribeCustomEvent(name: string, handler: Handler): () => void {
  const set = handlers.get(name) ?? new Set<Handler>();
  handlers.set(name, set);
  set.add(handler);
  return () => {
    set.delete(handler);
    if (set.size === 0) handlers.delete(name);
  };
}

/**
 * Subscribe from a component. The handler rides in a ref, so a panel can pass
 * an inline arrow function without re-subscribing on every render.
 */
export function useCustomEvent(name: string, handler: Handler): void {
  const ref = useRef(handler);
  ref.current = handler;
  useEffect(
    () => subscribeCustomEvent(name, (event) => ref.current(event)),
    [name],
  );
}
