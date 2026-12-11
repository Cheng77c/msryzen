# Frontend Guidelines (`agent-chat-ui/`)

## Key Directory Map (update in same commit when adding/moving major modules)
- `src/providers/` (`Stream.tsx`) — SSE streaming & thread activity state (single backend state projection)
- `src/components/` — UI components (PascalCase `.tsx`, e.g., chat column, workbench panel, approval cards)
- `src/hooks/` — custom hooks (`use-*.ts` kebab-case)
- `src/lib/` & `src/i18n/` — API clients, state helpers, zh/en i18n dictionaries
- `src/app/api/` — Next.js proxy routes; `src/generated/` — synced data-kinds & contracts (`scripts/sync-tool-schemas.mjs`; tool parameter schemas load live from `/api/tools/{name}`)

## Rules
- **Never infer backend state (TS-7)**: Runtime state (`running`, `waiting_approval`, `waiting_background`, `ended`), wakeups, background jobs, and stop markers come **solely** from `GET /thread-activity`. Never derive running state from message lists or local timers; never call `runs.list` from the browser.
- **Never fabricate session facts (TS-8)**: Do not synthesize tool receipts or fake messages; express platform actions via structured `additional_kwargs`.
- **TypeScript & React (TS-1..TS-6, Q1–Q5)**:
  - File ≤600 lines (tests ≤1000), function ≤150 lines, complexity ≤15, params ≤4, nesting ≤3.
  - No `any` (use `unknown` + narrowing); no nested ternaries (use `switch`, early return, or `Record<Kind, T>`).
  - Explicit `type XProps = {...}` (no `React.FC`); components use `function X(props: XProps)`, helpers/callbacks use arrow functions.
  - New file names: components PascalCase (`ChatColumn.tsx`), hooks `use-*.ts` kebab-case, other modules kebab-case.
  - Top-level hooks only; keep `exhaustive-deps` accurate; clean up timers/subscriptions in effect cleanup.
- **Copy & styling (TS-9)**: All UI copy goes through i18n with formal wording; product name is `MSRyzen`; never expose tool or function names in UI; prefer Tailwind classes over inline `style`.
- **Required checks (including production build G13)**:
  ```bash
  cd agent-chat-ui
  node scripts/sync-tool-schemas.mjs --check
  npx tsc --noEmit && npx eslint . --max-warnings 0 && npx vitest related <files> --run && npm run build
  ```
