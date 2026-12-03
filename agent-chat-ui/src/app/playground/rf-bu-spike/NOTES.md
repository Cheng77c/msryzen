# rf-bu-spike — verdict (2026-05-18)

**Question**: Which open-source framework can host the Bottom-up panel's manual DAG editor with: persistent drag, real-time edge re-route around obstacles, arrows, ELK initial layout, multi-tab isolation?

**Verdict**: ✅ **AntV X6 v3.1.7 + @antv/x6-react-shape v3.0.1** — lock in.

## Iteration log (what we ruled out and why)

| Try | Stack | Killed by |
|---|---|---|
| 1 | React Flow + custom `ElkRoutedEdge` (waypoints baked from ELK) | Waypoints didn't update on drag → edges floated where nodes used to be |
| 2 | React Flow + built-in `smoothstep` | Edges followed nodes but cut straight through other nodes |
| 3 | reaflow (ELK is layout authority) | `draggable={true}` worked visually but snapped back; ELK re-runs on every structural change, not what we want for manual composition |
| 4 | React Flow + `@tisoap/react-flow-smart-edge` (A*) | Worked, but A* is JS-side per-edge per-render — visibly chunky on 7+ nodes; arrows + node padding tuning still felt amateur |
| **5** | **AntV X6 + manhattan router (native obstacle avoidance)** | **Met all requirements, kept polish, native edge routing & hover ports** |

## What X6 gives us natively (no glue code needed)

- **Manhattan router with obstacle avoidance** — `router: { name: "manhattan", args: { padding, step } }`. Edges re-route in real time as nodes drag, never cross node bodies.
- **Rounded corners** — `connector: { name: "rounded", args: { radius: 10 } }`.
- **Arrows** — `attrs.line.targetMarker: { name: "block", width: 10, height: 10 }`.
- **HTML node body** — via `@antv/x6-react-shape` `register({ shape, component })`; the React component receives `node` and reads `node.getData()`.
- **Ports with hover-reveal** — declared via `ports.groups` + `ports.items`; opacity controlled by `.x6-node:hover .x6-port-body { opacity: 1 }` CSS override.
- **Pan + zoom** — `panning: true, mousewheel: { enabled: true, modifiers: ["ctrl","meta"] }`.
- **Drag-and-connect** — declared in `connecting: { router, connector, anchor, snap, allowBlank, allowLoop, allowMulti }`.

## What we still own (small)

- **Initial layout**: ELK via `elkjs/lib/elk.bundled.js` — runs once on template load + on Reset button. X6 has its own `@antv/layout-dagre` but we already had elkjs and the output is similar.
- **Position persistence**: listen to `'node:moved'` → mirror into our `tab.positions: Map<id, {x,y}>`.
- **Edge persistence**: listen to `'edge:connected'` with `isNew: true` → push into our `tab.edges`.
- **Tab data**: each tab keeps its own `steps + edges + positions`; the canvas is keyed on `tab.tab_id` so switching tabs remounts the X6 Graph cleanly.
- **Palette drop**: `dataTransfer.getData()` + `graph.clientToLocal({clientX, clientY})` → addNode at mouse coords.

## Locked production rules (carry into migration)

1. **Use `@antv/x6-react-shape` for all custom HTML nodes** — don't use the SVG-only built-in shapes.
2. **Register shapes once at module scope** behind an HMR-safe `let registered = false` guard.
3. **One Graph instance per tab**, keyed on `tab_id`. Disposed when tab unmounts.
4. **ELK whitelist semantics survive**: ELK only runs on (a) initial template load, (b) explicit Reset button. X6 owns positions otherwise. (No more "ELK runs on every change" worry — that was the reaflow trap.)
5. **Drag persistence** = `'node:moved'` event → setState. Don't try to derive positions from React props.
6. **Edge connect** = `'edge:connected'` with `isNew: true` — `isNew: false` fires on re-route after drag and would loop our state if we patched.
7. **Port hover-reveal** via global CSS rule — don't try to use x6 events to toggle opacity (timing is fragile).
8. **Edge `attrs` must be declared per-edge in `fromJSON()`** — declaring them in `connecting.createEdge()` only affects user-drawn edges, not fromJSON-loaded ones.

## Files in the spike

- `page.tsx` (~620 LOC) — full multi-tab editor
- This `NOTES.md`

## Not covered in the spike (defer to /sc:design)

- Saving to backend `draft_dag` schema (multi-tab persistence)
- Per-tab run history (`dag_tab_runs` table)
- Agent tool tab-addressing (`update_draft_dag` parameter for tab_id)
- RecoveryBanner integration
- Migrating the existing reaflow-based BottomUpPanel.tsx (1100 LOC) to X6
- Cycle detection on new edge connect (port from current code)
- Bundle impact: X6 + react-shape adds ~250 KB gzipped on top of existing
