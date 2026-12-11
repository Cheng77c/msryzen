-- MSRyzen jobs.db schema. Owned by topdown_agent/db/bootstrap.py.
-- Any change here bumps SCHEMA_VERSION (PRAGMA user_version); there are no migrations.
-- Each table names its only writer module; tests/invariants/test_table_writers.py enforces it.

-- ─────────────────────────── Sessions & Workspaces ───────────────────────────

-- writer: repos/threads.py   (L9 §3.3; roots are shared across conversations and never deleted with one)
CREATE TABLE roots (
    root_id      TEXT PRIMARY KEY,                 -- 'w_…' workspace root, 'x_…' external root
    kind         TEXT NOT NULL CHECK (kind IN ('workspace', 'external')),
    abs_path     TEXT NOT NULL,                    -- the only column in the schema that holds an absolute path (L9)
    workspace_id TEXT REFERENCES roots(root_id),   -- external only: the owning workspace root
    origin       TEXT CHECK (origin IS NULL OR origin IN ('user', 'auto')),   -- external only
    created_at   TEXT NOT NULL,
    CHECK ((kind = 'workspace' AND workspace_id IS NULL AND origin IS NULL)
        OR (kind = 'external' AND workspace_id IS NOT NULL AND origin IS NOT NULL)),
    UNIQUE (kind, abs_path, workspace_id)
) STRICT;
-- UNIQUE above treats NULL workspace_id as distinct; workspace roots need their own uniqueness.
CREATE UNIQUE INDEX uq_roots_workspace_path ON roots(abs_path) WHERE kind = 'workspace';
CREATE INDEX idx_roots_workspace ON roots(workspace_id);

-- writer: repos/threads.py
CREATE TABLE threads (
    thread_id         TEXT PRIMARY KEY,
    workspace_root_id TEXT NOT NULL REFERENCES roots(root_id),
    panel_type        TEXT NOT NULL DEFAULT 'top-down' CHECK (panel_type IN ('top-down', 'bottom-up')),
    created_at        TEXT NOT NULL
) STRICT;

-- writer: repos/threads.py
CREATE TABLE demo_sessions (
    thread_id         TEXT PRIMARY KEY REFERENCES threads(thread_id),
    workspace_root_id TEXT NOT NULL REFERENCES roots(root_id)
) STRICT;

-- writer: repos/threads.py   (sidebar project folders; not per conversation)
CREATE TABLE projects (
    root_id  TEXT PRIMARY KEY REFERENCES roots(root_id),   -- a project folder is a workspace root
    added_at TEXT NOT NULL
) STRICT;

-- ─────────────────────────── Lineage & Nodes ───────────────────────────

-- writer: repos/lineage.py
CREATE TABLE lineage_roots (
    root_id         TEXT PRIMARY KEY,
    thread_id       TEXT NOT NULL,
    input_root_id   TEXT NOT NULL REFERENCES roots(root_id),
    input_rel       TEXT NOT NULL,
    tree_generation INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL
) STRICT;
CREATE INDEX idx_lineage_roots_thread ON lineage_roots(thread_id);

-- writer: repos/lineage.py
CREATE TABLE nodes (
    node_id            TEXT PRIMARY KEY,
    root_id            TEXT NOT NULL REFERENCES lineage_roots(root_id),
    job_group_id       TEXT,
    parent_node_id     TEXT REFERENCES nodes(node_id),
    parent_node_ids    TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(parent_node_ids)),
    parent_version     INTEGER NOT NULL DEFAULT 1,
    parent_versions    TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(parent_versions)),
    sweep_run_id       TEXT REFERENCES sweep_runs(run_id),
    tool               TEXT,                       -- NULL only for DATASET nodes
    run_id             TEXT UNIQUE,
    latest_run_id      TEXT,
    identity           TEXT,
    status             TEXT NOT NULL CHECK (status IN (
                           'DRAFT', 'PENDING', 'RUNNING', 'CANCEL_REQUESTED',
                           'COMPLETED', 'FAILED', 'CANCELLED', 'DATASET')),
    submitted_at       TEXT NOT NULL,
    started_at         TEXT,
    finished_at        TEXT,
    frozen_at          TEXT,
    params_json        TEXT NOT NULL CHECK (json_valid(params_json)),
    params_fingerprint TEXT NOT NULL,
    output_root_id     TEXT REFERENCES roots(root_id),
    output_rel         TEXT,
    error_code         TEXT,
    error_message      TEXT,
    cancel_reason      TEXT,
    exit_code          INTEGER,
    duration_seconds   REAL,
    warnings_json      TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(warnings_json)),
    metadata_json      TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(metadata_json)),
    log_rel            TEXT,                       -- relative to output_root_id
    log_tail           TEXT,
    agent_note         TEXT,
    user_tags          TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(user_tags)),
    position_x         REAL,
    position_y         REAL,
    CHECK ((status = 'DATASET') = (tool IS NULL)),
    CHECK ((output_root_id IS NULL) = (output_rel IS NULL)),
    CHECK (log_rel IS NULL OR output_root_id IS NOT NULL)
) STRICT;
CREATE INDEX idx_nodes_root          ON nodes(root_id);
CREATE INDEX idx_nodes_job_group     ON nodes(job_group_id);
CREATE INDEX idx_nodes_parent_status ON nodes(parent_node_id, status);
CREATE INDEX idx_nodes_parent_node_ids ON nodes(parent_node_ids);
CREATE INDEX idx_nodes_status        ON nodes(status);
CREATE INDEX idx_nodes_output        ON nodes(output_root_id, output_rel);
CREATE INDEX idx_nodes_sweep_run     ON nodes(sweep_run_id);

-- writer: repos/lineage.py
CREATE TABLE node_inputs (
    node_id            TEXT NOT NULL REFERENCES nodes(node_id),
    ordinal            INTEGER NOT NULL,
    role               TEXT NOT NULL,
    name               TEXT NOT NULL,
    input_root_id      TEXT NOT NULL REFERENCES roots(root_id),
    input_rel          TEXT NOT NULL,
    format             TEXT,
    source_node_id     TEXT,
    source_output_name TEXT,
    is_required        INTEGER NOT NULL DEFAULT 1 CHECK (is_required IN (0, 1)),
    staged_as          TEXT,
    PRIMARY KEY (node_id, ordinal)
) STRICT;

-- writer: repos/lineage.py
CREATE TABLE node_outputs (
    node_id    TEXT NOT NULL REFERENCES nodes(node_id),
    ordinal    INTEGER NOT NULL,
    output_root_id TEXT NOT NULL REFERENCES roots(root_id),
    output_rel     TEXT NOT NULL,
    is_partial INTEGER NOT NULL DEFAULT 0 CHECK (is_partial IN (0, 1)),
    PRIMARY KEY (node_id, ordinal)
) STRICT;

-- ─────────────────────────── Node Executions ───────────────────────────

-- writer: repos/node_runs.py
CREATE TABLE node_runs (
    run_id             TEXT PRIMARY KEY,
    node_id            TEXT NOT NULL REFERENCES nodes(node_id),
    version            INTEGER NOT NULL,
    params_json        TEXT NOT NULL CHECK (json_valid(params_json)),
    params_fingerprint TEXT NOT NULL,
    status             TEXT NOT NULL,
    submitted_at       TEXT NOT NULL,
    started_at         TEXT,
    finished_at        TEXT,
    duration_seconds   REAL,
    output_root_id     TEXT REFERENCES roots(root_id),
    output_rel         TEXT,
    output_files_json  TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(output_files_json)),   -- paths relative to output_root_id
    log_rel            TEXT,                       -- relative to output_root_id
    log_tail           TEXT,
    error_code         TEXT,
    error_message      TEXT,
    exit_code          INTEGER,
    warnings_json      TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(warnings_json)),
    metadata_json      TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(metadata_json)),
    UNIQUE (node_id, version),
    CHECK ((output_root_id IS NULL) = (output_rel IS NULL)),
    CHECK (log_rel IS NULL OR output_root_id IS NOT NULL)
) STRICT;
CREATE INDEX idx_node_runs_node ON node_runs(node_id, version DESC);

-- writer: repos/node_runs.py   (process identity of a running node; a lease held by owner_pid+owner_ctime)
CREATE TABLE active_runs (
    node_id          TEXT PRIMARY KEY REFERENCES nodes(node_id),
    run_id           TEXT NOT NULL,
    node_run_id      TEXT,
    registered_at    TEXT NOT NULL,
    owner_pid        INTEGER,
    owner_ctime      REAL,
    receipt_token    TEXT,
    platform         TEXT,
    boot_id          TEXT,
    supervisor_pid   INTEGER,
    supervisor_ctime REAL,
    launcher_pid     INTEGER,
    launcher_ctime   REAL,
    tool_pid         INTEGER,
    tool_pgid        INTEGER,
    tool_sid         INTEGER,
    tool_ctime       REAL,
    pid_ns           INTEGER,
    tool_pid_ns      INTEGER,
    identity_json    TEXT CHECK (identity_json IS NULL OR json_valid(identity_json))
) STRICT;

-- ─────────────────────────── Requests & Segments (L1 / L6 / L4) ───────────────────────────

-- writer: repos/agent_requests.py   (enums and transitions: L1 §4.1-§4.4, agent/request_state.py)
CREATE TABLE agent_request (
    request_id                 TEXT PRIMARY KEY,           -- 'req-' + origin user message id (L1 §4.5)
    thread_id                  TEXT NOT NULL,
    state                      TEXT NOT NULL CHECK (state IN (
                                   'working', 'waiting_approval', 'waiting_background', 'waiting_user',
                                   'done', 'stopped', 'error', 'superseded')),
    opened_by                  TEXT NOT NULL CHECK (opened_by IN ('user', 'goal', 'wake')),
    user_message_id            TEXT,
    current_run_id             TEXT,
    current_segment_kind       TEXT CHECK (current_segment_kind IN (
                                   'user', 'wake', 'approval_resume', 'goal_continue', 'goal_closing', 'other')),
    current_segment_started_at TEXT,
    last_exit                  TEXT CHECK (last_exit IN (
                                   'reply_done', 'waiting_background', 'waiting_approval', 'waiting_user',
                                   'limit', 'stopped', 'error', 'noop')),
    last_exit_code             TEXT,
    checks_fired_json          TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(checks_fired_json)),
    attention_json             TEXT CHECK (attention_json IS NULL OR json_valid(attention_json)),
    stopped_at                 TEXT,
    created_at                 TEXT NOT NULL,
    updated_at                 TEXT NOT NULL,
    ended_at                   TEXT,
    rev                        INTEGER NOT NULL DEFAULT 0,
    CHECK ((opened_by = 'user') = (user_message_id IS NOT NULL)),
    CHECK ((current_run_id IS NULL) = (current_segment_kind IS NULL)),
    CHECK ((current_run_id IS NULL) = (current_segment_started_at IS NULL)),
    CHECK ((state = 'stopped') = (stopped_at IS NOT NULL))
) STRICT;
CREATE UNIQUE INDEX uq_agent_request_open ON agent_request(thread_id)
    WHERE state IN ('working', 'waiting_approval', 'waiting_background', 'waiting_user');
CREATE INDEX idx_agent_request_thread ON agent_request(thread_id, created_at);
CREATE TRIGGER trg_agent_request_rev AFTER UPDATE OF
    state, current_run_id, last_exit, checks_fired_json, attention_json, stopped_at, ended_at ON agent_request
BEGIN
    UPDATE agent_request SET rev = rev + 1 WHERE request_id = NEW.request_id;
END;

-- writer: repos/agent_segments.py   (one row per ended root LangGraph run; counters accumulate in the
--         L1 in-memory segment registry and are written once from request_scope's root-run callback)
CREATE TABLE agent_segment (
    run_id                 TEXT PRIMARY KEY,           -- LangGraph run id
    request_id             TEXT NOT NULL REFERENCES agent_request(request_id),
    thread_id              TEXT NOT NULL,
    seq                    INTEGER NOT NULL CHECK (seq >= 1),
    segment_kind           TEXT NOT NULL CHECK (segment_kind IN (
                               'user', 'wake', 'approval_resume', 'goal_continue', 'goal_closing', 'other')),
    segment_mode           TEXT NOT NULL DEFAULT 'continue' CHECK (segment_mode IN ('continue', 'report')),
    started_at             TEXT NOT NULL,
    ended_at               TEXT NOT NULL,
    duration_ms            INTEGER NOT NULL CHECK (duration_ms >= 0),
    exit                   TEXT NOT NULL CHECK (exit IN (
                               'reply_done', 'waiting_background', 'waiting_approval', 'waiting_user',
                               'limit', 'stopped', 'error', 'noop')),
    exit_code              TEXT,                       -- upper-case code from L1 §4.2 / L2 / L3; cause is derived on read
    checks_fired_json      TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(checks_fired_json)),   -- e.g. ["unkept_promise"] or ["unkept_promise:error"] (L1 §3.4, A9)
    memory_ops_json        TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(memory_ops_json)),     -- [{"op","scope","name"}], L11 §3.5
    waiting_run_ids_json   TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(waiting_run_ids_json)),
    submitted_run_ids_json TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(submitted_run_ids_json)),
    subagent_task_ids_json TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(subagent_task_ids_json)),  -- runs.run_id of kind 'subagent' started in this segment (L5S §10)
    request_model          TEXT,
    response_models_json   TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(response_models_json)),
    provider               TEXT,
    llm_calls              INTEGER NOT NULL DEFAULT 0,
    tool_calls             INTEGER NOT NULL DEFAULT 0,
    tool_calls_by_name_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(tool_calls_by_name_json)),
    tool_errors            INTEGER NOT NULL DEFAULT 0,
    error_kinds_json       TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(error_kinds_json)),
    max_repeat_call        INTEGER NOT NULL DEFAULT 0,
    repeat_fingerprint     TEXT,
    input_tokens           INTEGER NOT NULL DEFAULT 0, -- all input incl. cache reads and writes (L10 §2.4)
    output_tokens          INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens      INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens     INTEGER NOT NULL DEFAULT 0,
    cache_supported        INTEGER CHECK (cache_supported IN (0, 1)),   -- NULL: no model call in this segment (L10 §11.5)
    approvals_requested    INTEGER NOT NULL DEFAULT 0,
    anomaly_flags_json     TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(anomaly_flags_json)),
    app_version            TEXT NOT NULL,
    UNIQUE (request_id, seq)
) STRICT;
CREATE INDEX idx_agent_segment_thread ON agent_segment(thread_id, ended_at);
CREATE INDEX idx_agent_segment_ended  ON agent_segment(ended_at);
CREATE TRIGGER trg_agent_segment_write_once BEFORE UPDATE ON agent_segment
BEGIN
    SELECT RAISE(ABORT, 'agent_segment rows are written once');
END;

-- ─────────────────────────── Job Runs (L3) ───────────────────────────

-- writer: runtime/run_table.py   (job kinds are spelled exactly as below everywhere; never 'shell')
CREATE TABLE runs (
    run_id            TEXT PRIMARY KEY,
    kind              TEXT NOT NULL CHECK (kind IN ('workflow', 'bash', 'conversion', 'autosearch', 'subagent')),
    thread_id         TEXT NOT NULL,
    request_id        TEXT REFERENCES agent_request(request_id),
    notify            INTEGER NOT NULL DEFAULT 0 CHECK (notify IN (0, 1)),
    job_group_id      TEXT UNIQUE,
    panel             TEXT CHECK (panel IN ('top-down', 'bottom-up')),
    tab_id            TEXT,
    tab_version       INTEGER,
    idempotency_key   TEXT,
    source            TEXT NOT NULL DEFAULT 'inline',
    state             TEXT NOT NULL CHECK (state IN (
                          'QUEUED', 'RUNNING', 'CANCEL_REQUESTED', 'NEEDS_DECISION', 'INTERRUPTED',
                          'COMPLETED', 'FAILED', 'CANCELLED')),
    attempt           INTEGER NOT NULL DEFAULT 1 CHECK (attempt >= 1),
    plan_json         TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(plan_json)),
    plan_hash         TEXT,
    tab_snapshot_json TEXT CHECK (tab_snapshot_json IS NULL OR json_valid(tab_snapshot_json)),
    submitted_at      TEXT NOT NULL,
    started_at        TEXT,
    backgrounded_at   TEXT,
    finished_at       TEXT,
    cancel_reason     TEXT,
    error_code        TEXT,
    error_message     TEXT,
    end_reason        TEXT,
    step_errors_json  TEXT CHECK (step_errors_json IS NULL OR json_valid(step_errors_json)),
    metadata_json     TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(metadata_json)),
    owner_pid         INTEGER,
    owner_ctime       REAL,
    rev               INTEGER NOT NULL DEFAULT 0,
    CHECK (kind <> 'workflow' OR (panel IS NOT NULL AND job_group_id IS NOT NULL)),
    CHECK (kind <> 'subagent' OR tab_id IS NULL)   -- subagent tasks never hold a tab's run lock
) STRICT;
CREATE UNIQUE INDEX uq_runs_active_tab ON runs(thread_id, panel, tab_id)
    WHERE tab_id IS NOT NULL AND state IN ('QUEUED', 'RUNNING', 'CANCEL_REQUESTED', 'NEEDS_DECISION');
CREATE UNIQUE INDEX uq_runs_idempotency ON runs(thread_id, idempotency_key)
    WHERE idempotency_key IS NOT NULL;
CREATE INDEX idx_runs_thread_tab     ON runs(thread_id, panel, tab_id, submitted_at);
CREATE INDEX idx_runs_thread_state   ON runs(thread_id, state);
CREATE INDEX idx_runs_request_state  ON runs(request_id, state);
CREATE TRIGGER trg_runs_rev AFTER UPDATE OF
    state, attempt, started_at, backgrounded_at, finished_at, cancel_reason, error_code, error_message,
    end_reason, notify, owner_pid, owner_ctime ON runs
BEGIN
    UPDATE runs SET rev = rev + 1 WHERE run_id = NEW.run_id;
END;

-- writer: runtime/run_table.py
CREATE TABLE run_decisions (
    decision_id     INTEGER PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES runs(run_id),
    pass_no         INTEGER NOT NULL,
    kind            TEXT NOT NULL CHECK (kind IN ('offered', 'decided', 'reverted')),
    action          TEXT CHECK (action IN ('retry_failed', 'exclude_and_continue', 'accept_and_continue')),
    payload_json    TEXT CHECK (payload_json IS NULL OR json_valid(payload_json)),
    pass_started_at TEXT,
    created_at      TEXT NOT NULL
) STRICT;
CREATE INDEX idx_run_decisions_run ON run_decisions(run_id, decision_id);
CREATE TRIGGER trg_run_decisions_ins_rev AFTER INSERT ON run_decisions
BEGIN
    UPDATE runs SET rev = rev + 1 WHERE run_id = NEW.run_id;
END;
CREATE TRIGGER trg_run_decisions_upd_rev AFTER UPDATE ON run_decisions
BEGIN
    UPDATE runs SET rev = rev + 1 WHERE run_id = NEW.run_id;
END;

-- writer: repos/tool_tasks.py   (tool acquisition and setup jobs; separate from compute runs)
CREATE TABLE tool_tasks (
    task_id               TEXT PRIMARY KEY,
    kind                  TEXT NOT NULL CHECK (kind IN ('module_install', 'restricted_acquire', 'pack_acquire')),
    targets_json          TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(targets_json)),
    thread_id             TEXT,
    request_id            TEXT REFERENCES agent_request(request_id),
    status                TEXT NOT NULL CHECK (status IN (
                              'queued', 'running', 'awaiting_user', 'completed', 'failed', 'cancelled')),
    stage                 TEXT NOT NULL CHECK (stage IN (
                              'queued', 'downloading', 'verifying', 'extracting', 'installing_runtime',
                              'reloading', 'awaiting_user', 'done', 'error', 'cancelled')),
    downloaded_bytes      INTEGER NOT NULL DEFAULT 0 CHECK (downloaded_bytes >= 0),
    total_bytes           INTEGER CHECK (total_bytes IS NULL OR total_bytes >= 0),
    message               TEXT NOT NULL DEFAULT '',
    error_code            TEXT,
    next_step             TEXT,
    official_url          TEXT,
    license_url           TEXT,
    awaiting_reason       TEXT,
    awaiting_payload_json TEXT CHECK (awaiting_payload_json IS NULL OR json_valid(awaiting_payload_json)),
    result_json           TEXT CHECK (result_json IS NULL OR json_valid(result_json)),
    recoverable           INTEGER NOT NULL DEFAULT 0 CHECK (recoverable IN (0, 1)),
    attempt               INTEGER NOT NULL DEFAULT 1 CHECK (attempt >= 1),
    owner_pid             INTEGER,
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL,
    finished_at           TEXT,
    CHECK ((status IN ('completed', 'failed', 'cancelled')) = (finished_at IS NOT NULL)),
    CHECK ((status = 'awaiting_user') = (stage = 'awaiting_user')),
    CHECK (request_id IS NULL OR thread_id IS NOT NULL)
) STRICT;
CREATE INDEX idx_tool_tasks_status         ON tool_tasks(status);
CREATE INDEX idx_tool_tasks_thread         ON tool_tasks(thread_id, created_at DESC);
CREATE INDEX idx_tool_tasks_request_status ON tool_tasks(request_id, status);
CREATE INDEX idx_tool_tasks_created        ON tool_tasks(created_at DESC, task_id DESC);

-- writer: repos/wake_outbox.py   (rows are inserted inside the caller's transaction; see L8 §4.2)
CREATE TABLE wake_outbox (
    notice_id    TEXT PRIMARY KEY,                 -- deterministic: run_id + attempt + event, goal_id + seq + event, or tool_task_id + attempt + event
    thread_id    TEXT NOT NULL,
    request_id   TEXT REFERENCES agent_request(request_id),
    run_id       TEXT REFERENCES runs(run_id),
    tool_task_id TEXT REFERENCES tool_tasks(task_id),
    event        TEXT NOT NULL CHECK (event IN (
                     'final', 'interrupted', 'needs_decision', 'progress', 'samples_confirmed', 'resumed',
                     'goal_continue', 'goal_closing',
                     'tool_acquire_completed', 'tool_acquire_failed', 'tool_acquire_awaiting_user')),
    is_last      INTEGER NOT NULL DEFAULT 0 CHECK (is_last IN (0, 1)),
    facts_json   TEXT NOT NULL CHECK (json_valid(facts_json)),
    created_at   TEXT NOT NULL,
    attempts     INTEGER NOT NULL DEFAULT 0,
    next_try_at  TEXT,
    delivered_at TEXT,
    delivered_as TEXT CHECK (delivered_as IN ('run', 'history')),
    CHECK ((delivered_at IS NULL) = (delivered_as IS NULL)),
    CHECK (NOT (run_id IS NOT NULL AND tool_task_id IS NOT NULL)),
    CHECK (event NOT IN ('tool_acquire_completed', 'tool_acquire_failed', 'tool_acquire_awaiting_user')
           OR (run_id IS NULL AND tool_task_id IS NOT NULL))
) STRICT;
CREATE INDEX idx_wake_outbox_pending   ON wake_outbox(next_try_at) WHERE delivered_at IS NULL;
CREATE INDEX idx_wake_outbox_thread    ON wake_outbox(thread_id, delivered_at);
CREATE INDEX idx_wake_outbox_tool_task ON wake_outbox(tool_task_id) WHERE tool_task_id IS NOT NULL;

-- ─────────────────────────── Goal Mode (L7) ───────────────────────────

-- writer: repos/goals.py   (transitions: agent/goal_state.py, a pure function)
CREATE TABLE goal (
    goal_id                   TEXT PRIMARY KEY,
    thread_id                 TEXT NOT NULL,
    objective                 TEXT NOT NULL,
    status                    TEXT NOT NULL CHECK (status IN (
                                  'active', 'paused', 'budget_paused', 'waiting_user',
                                  'complete', 'complete_with_gaps', 'impossible', 'ended')),
    cause                     TEXT CHECK (cause IN ('user', 'stop', 'model_unavailable', 'turn_errors')),
    wait_kind                 TEXT CHECK (wait_kind IN (
                                  'confirm_closure', 'confirm_ledger', 'needs_user', 'sample_manifest',
                                  'no_progress', 'repeat_call', 'verify_repeat', 'empty_turns')),
    wait_params_json          TEXT CHECK (wait_params_json IS NULL OR json_valid(wait_params_json)),
    ledger_state              TEXT NOT NULL DEFAULT 'draft' CHECK (ledger_state IN ('draft', 'frozen')),
    ledger_version            INTEGER NOT NULL DEFAULT 0,
    ledger_confirmed_by_user  INTEGER NOT NULL DEFAULT 0 CHECK (ledger_confirmed_by_user IN (0, 1)),
    pending_changes_json      TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(pending_changes_json)),
    budget_turns              INTEGER,
    budget_seconds            REAL,
    budget_tokens             INTEGER,
    max_turn_calls            INTEGER NOT NULL DEFAULT 60 CHECK (max_turn_calls >= 1),
    turns                     INTEGER NOT NULL DEFAULT 0,
    active_seconds            REAL NOT NULL DEFAULT 0,
    active_since              TEXT,
    tokens                    INTEGER NOT NULL DEFAULT 0,
    tokens_total_incl_cache   INTEGER NOT NULL DEFAULT 0,
    tokens_while_paused       INTEGER NOT NULL DEFAULT 0,
    auto_approvals            INTEGER NOT NULL DEFAULT 0,
    declines                  INTEGER NOT NULL DEFAULT 0,
    retry_after               TEXT,
    controller_json           TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(controller_json)),
    agent_note                TEXT,
    usage_final_json          TEXT CHECK (usage_final_json IS NULL OR json_valid(usage_final_json)),
    created_at                TEXT NOT NULL,
    updated_at                TEXT NOT NULL,
    rev                       INTEGER NOT NULL DEFAULT 0,
    CHECK ((status = 'paused') = (cause IS NOT NULL)),
    CHECK ((status = 'waiting_user') = (wait_kind IS NOT NULL)),
    CHECK ((status = 'active') = (active_since IS NOT NULL))
) STRICT;
CREATE UNIQUE INDEX uq_goal_open ON goal(thread_id)
    WHERE status IN ('active', 'paused', 'budget_paused', 'waiting_user');
CREATE INDEX idx_goal_thread ON goal(thread_id, created_at);

-- writer: repos/goals.py   (status is written only by the platform verifier path)
CREATE TABLE goal_requirement (
    goal_id              TEXT NOT NULL REFERENCES goal(goal_id),
    req_id               TEXT NOT NULL,            -- 'R1', 'R2', ...
    ordinal              INTEGER NOT NULL,
    excerpt              TEXT NOT NULL,
    source               TEXT NOT NULL CHECK (source IN ('objective', 'implied', 'user')),
    check_kind           TEXT NOT NULL CHECK (check_kind IN ('run', 'artifact', 'replay', 'judgment')),
    acceptance           TEXT NOT NULL,
    reason               TEXT,
    ambiguous            INTEGER NOT NULL DEFAULT 0 CHECK (ambiguous IN (0, 1)),
    interpretations_json TEXT CHECK (interpretations_json IS NULL OR json_valid(interpretations_json)),
    status               TEXT NOT NULL DEFAULT 'open' CHECK (status IN (
                             'open', 'proven', 'needs_user', 'failed', 'missing')),
    last_failures_json   TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(last_failures_json)),
    added_by             TEXT NOT NULL CHECK (added_by IN ('agent', 'user', 'platform')),
    added_at             TEXT NOT NULL,
    retired_at           TEXT,
    updated_at           TEXT NOT NULL,
    PRIMARY KEY (goal_id, req_id),
    UNIQUE (goal_id, ordinal)
) STRICT;

-- writer: repos/goals.py   (one claim and its verification; evidence is frozen at insert)
CREATE TABLE goal_claim (
    claim_id        TEXT PRIMARY KEY,
    goal_id         TEXT NOT NULL REFERENCES goal(goal_id),
    segment_run_id  TEXT NOT NULL,                 -- LangGraph run that made the claim
    ledger_version  INTEGER NOT NULL,
    evidence_json   TEXT NOT NULL CHECK (json_valid(evidence_json)),
    signatures_json TEXT NOT NULL CHECK (json_valid(signatures_json)),
    note            TEXT,
    state           TEXT NOT NULL DEFAULT 'pending' CHECK (state IN (
                        'pending', 'passed', 'needs_user', 'failed', 'superseded', 'void')),
    proposed_label  TEXT CHECK (proposed_label IN ('complete', 'complete_with_gaps', 'impossible')),
    failures_json   TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(failures_json)),
    claimed_at      TEXT NOT NULL,
    verified_at     TEXT,
    CHECK ((state = 'pending') = (verified_at IS NULL))
) STRICT;
CREATE UNIQUE INDEX uq_goal_claim_pending ON goal_claim(goal_id) WHERE state = 'pending';
CREATE INDEX idx_goal_claim_goal ON goal_claim(goal_id, claimed_at);
CREATE TRIGGER trg_goal_claim_evidence_frozen
BEFORE UPDATE OF goal_id, segment_run_id, ledger_version, evidence_json, signatures_json, claimed_at ON goal_claim
BEGIN
    SELECT RAISE(ABORT, 'goal_claim evidence is frozen');
END;

-- ─────────────────────────── Graph Docs & User Ops Log ───────────────────────────

-- writer: repos/graph_docs.py
CREATE TABLE graph_docs (
    thread_id  TEXT PRIMARY KEY,
    doc_json   TEXT NOT NULL CHECK (json_valid(doc_json)),
    version    INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
) STRICT;
CREATE INDEX idx_graph_docs_updated ON graph_docs(updated_at);

-- writer: repos/user_ops.py
CREATE TABLE recent_user_ops (
    id          INTEGER PRIMARY KEY,
    thread_id   TEXT NOT NULL,
    op          TEXT NOT NULL,
    node_id     TEXT,
    detail_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(detail_json)),
    at          TEXT NOT NULL
) STRICT;
CREATE INDEX idx_recent_user_ops_thread ON recent_user_ops(thread_id, id DESC);

-- ─────────────────────────── AutoSearch ───────────────────────────

-- writer: repos/sweeps.py   (the runner process writes only through the backend RPC)
CREATE TABLE sweep_runs (
    run_id                  TEXT PRIMARY KEY,
    thread_id               TEXT NOT NULL,
    config_json             TEXT NOT NULL CHECK (json_valid(config_json)),
    state                   TEXT NOT NULL CHECK (state IN (
                                'CREATED', 'RUNNING', 'PAUSED', 'AWAITING_APPROVAL', 'FALLBACK_TAKEN',
                                'INTERRUPTED', 'COMPLETED', 'ABORTED')),
    interrupt_reason        TEXT,
    outputs_root_id         TEXT REFERENCES roots(root_id),
    outputs_rel             TEXT,
    final_report_rel        TEXT,                  -- relative to outputs_root_id
    comparability_uncertain INTEGER NOT NULL DEFAULT 0 CHECK (comparability_uncertain IN (0, 1)),
    created_at              TEXT NOT NULL,
    started_at              TEXT,
    finished_at             TEXT,
    heartbeat_at            TEXT,
    last_user_response_at   TEXT,
    hidden_at               TEXT,                  -- user hid it in the list; outputs kept
    CHECK ((outputs_root_id IS NULL) = (outputs_rel IS NULL)),
    CHECK (final_report_rel IS NULL OR outputs_root_id IS NOT NULL)
) STRICT;
CREATE INDEX idx_sweep_runs_thread  ON sweep_runs(thread_id);
CREATE INDEX idx_sweep_runs_state   ON sweep_runs(state);
CREATE INDEX idx_sweep_runs_created ON sweep_runs(created_at);
CREATE INDEX idx_sweep_runs_hidden  ON sweep_runs(hidden_at);

-- writer: repos/sweeps.py
CREATE TABLE sweep_cycles (
    run_id             TEXT NOT NULL REFERENCES sweep_runs(run_id),
    cycle_id           INTEGER NOT NULL,
    status             TEXT NOT NULL CHECK (status IN ('ok', 'degraded', 'aborted')),
    stage_outputs_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(stage_outputs_json)),
    best_metric_value  REAL,
    notes              TEXT,
    started_at         TEXT NOT NULL,
    finished_at        TEXT,
    PRIMARY KEY (run_id, cycle_id)
) STRICT;
CREATE INDEX idx_sweep_cycles_status ON sweep_cycles(status);

-- writer: repos/sweeps.py
CREATE TABLE sweep_proposals (
    proposal_id          TEXT PRIMARY KEY,
    run_id               TEXT NOT NULL REFERENCES sweep_runs(run_id),
    cycle_id             INTEGER NOT NULL,
    stage                TEXT NOT NULL,
    op_type              TEXT NOT NULL,
    op_args_json         TEXT NOT NULL CHECK (json_valid(op_args_json)),
    rationale            TEXT,
    risk_assessment_json TEXT NOT NULL CHECK (json_valid(risk_assessment_json)),
    decision             TEXT NOT NULL CHECK (decision IN ('accepted', 'rejected', 'fallback_taken', 'pending')),
    decided_at           TEXT,
    decided_by           TEXT CHECK (decided_by IN ('user', 'auto', 'fallback')),
    fallback_action      TEXT,
    FOREIGN KEY (run_id, cycle_id) REFERENCES sweep_cycles(run_id, cycle_id)
) STRICT;
CREATE INDEX idx_sweep_proposals_run      ON sweep_proposals(run_id);
CREATE INDEX idx_sweep_proposals_decision ON sweep_proposals(decision);
CREATE INDEX idx_sweep_proposals_pending  ON sweep_proposals(run_id, decision) WHERE decision = 'pending';

-- writer: repos/sweeps.py
CREATE TABLE cycle_stage_outputs (
    run_id          TEXT NOT NULL REFERENCES sweep_runs(run_id),
    cycle_id        INTEGER NOT NULL,
    stage_order     INTEGER NOT NULL,
    stage_name      TEXT NOT NULL,
    summary         TEXT,
    metadata_json   TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(metadata_json)),
    fallback_used   INTEGER NOT NULL DEFAULT 0 CHECK (fallback_used IN (0, 1)),
    fallback_reason TEXT,
    fallback_from   TEXT,
    emitted_at      TEXT NOT NULL,
    PRIMARY KEY (run_id, cycle_id, stage_name),
    FOREIGN KEY (run_id, cycle_id) REFERENCES sweep_cycles(run_id, cycle_id)
) STRICT;
CREATE INDEX idx_cycle_stage_outputs_order ON cycle_stage_outputs(run_id, cycle_id, stage_order);
CREATE INDEX idx_cycle_stage_outputs_stage ON cycle_stage_outputs(run_id, stage_name);

-- ─────────────────────────── Artifacts ───────────────────────────

-- writer: repos/artifacts.py
CREATE TABLE artifacts (
    artifact_id  TEXT NOT NULL,
    version      INTEGER NOT NULL,
    thread_id    TEXT NOT NULL,
    title        TEXT NOT NULL,
    kind         TEXT,
    mime         TEXT,
    snapshot_rel   TEXT NOT NULL,                  -- relative to the workspace root (.msryzen/artifacts/<id>/vN-<name>)
    sha256         TEXT NOT NULL,
    bytes          INTEGER NOT NULL,
    provenance     TEXT NOT NULL DEFAULT 'external' CHECK (provenance IN ('tool', 'external')),
    source_root_id TEXT REFERENCES roots(root_id),
    source_rel     TEXT,
    source_state   TEXT NOT NULL DEFAULT 'pending' CHECK (source_state IN (
                       'bound', 'pending', 'none', 'diverged', 'missing')),
    created_at     TEXT NOT NULL,
    PRIMARY KEY (artifact_id, version),
    CHECK ((source_root_id IS NULL) = (source_rel IS NULL))
) STRICT;
CREATE INDEX idx_artifacts_thread_snapshot ON artifacts(thread_id, snapshot_rel, version DESC);
CREATE INDEX idx_artifacts_source ON artifacts(source_root_id, source_rel);

-- ─────────────────────────── Sample Manifests (project-scoped, never deleted) ───────────────────────────

-- writer: repos/sample_manifests.py
CREATE TABLE sample_manifests (
    manifest_id     TEXT PRIMARY KEY,
    project_root_id TEXT NOT NULL REFERENCES roots(root_id),
    name            TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    archived_at     TEXT,
    UNIQUE (project_root_id, name)
) STRICT;
CREATE TRIGGER trg_sample_manifests_identity_frozen
BEFORE UPDATE OF manifest_id, project_root_id, name, created_at ON sample_manifests
BEGIN
    SELECT RAISE(ABORT, 'a sample manifest identity is frozen');
END;
CREATE TRIGGER trg_sample_manifests_no_delete BEFORE DELETE ON sample_manifests
BEGIN
    SELECT RAISE(ABORT, 'sample manifests are never deleted');
END;
-- INSERT OR REPLACE deletes the old row without firing delete triggers; block it here.
CREATE TRIGGER trg_sample_manifests_no_replace BEFORE INSERT ON sample_manifests
WHEN EXISTS (SELECT 1 FROM sample_manifests WHERE manifest_id = NEW.manifest_id
             OR (project_root_id = NEW.project_root_id AND name = NEW.name))
BEGIN
    SELECT RAISE(ABORT, 'sample manifests are never replaced');
END;

-- writer: repos/sample_manifests.py
CREATE TABLE sample_manifest_versions (
    manifest_id  TEXT NOT NULL REFERENCES sample_manifests(manifest_id),
    version      INTEGER NOT NULL,
    status       TEXT NOT NULL CHECK (status IN ('proposed', 'confirmed', 'discarded')),
    origin       TEXT NOT NULL CHECK (origin IN ('user', 'agent', 'import')),
    rows_json    TEXT NOT NULL CHECK (json_valid(rows_json)),
    plexes_json  TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(plexes_json)),
    content_hash TEXT NOT NULL,
    base_version INTEGER,
    created_at   TEXT NOT NULL,
    confirmed_at TEXT,
    decided_by   TEXT,
    note         TEXT,
    PRIMARY KEY (manifest_id, version)
) STRICT;
CREATE TRIGGER trg_sample_manifest_versions_content_frozen
BEFORE UPDATE OF manifest_id, version, origin, rows_json, plexes_json, content_hash, base_version, created_at
ON sample_manifest_versions
BEGIN
    SELECT RAISE(ABORT, 'sample manifest versions are immutable');
END;
CREATE TRIGGER trg_sample_manifest_versions_status_once
BEFORE UPDATE OF status, confirmed_at, decided_by, note ON sample_manifest_versions
WHEN OLD.status <> 'proposed'
BEGIN
    SELECT RAISE(ABORT, 'a decided sample manifest version cannot change');
END;
CREATE TRIGGER trg_sample_manifest_versions_no_delete BEFORE DELETE ON sample_manifest_versions
BEGIN
    SELECT RAISE(ABORT, 'sample manifest versions are never deleted');
END;
CREATE TRIGGER trg_sample_manifest_versions_no_replace BEFORE INSERT ON sample_manifest_versions
WHEN EXISTS (SELECT 1 FROM sample_manifest_versions WHERE manifest_id = NEW.manifest_id AND version = NEW.version)
BEGIN
    SELECT RAISE(ABORT, 'sample manifest versions are never replaced');
END;

-- ─────────────────────────── Session Deletion Bookkeeping ───────────────────────────

-- writer: repos/deletion.py
CREATE TABLE pending_deletions (
    thread_id  TEXT PRIMARY KEY,
    stage      TEXT NOT NULL CHECK (stage IN ('stopping', 'db_deleted')),
    undo_json  TEXT CHECK (undo_json IS NULL OR json_valid(undo_json)),
    last_error TEXT,
    started_at TEXT NOT NULL
) STRICT;

-- writer: repos/deletion.py
CREATE TABLE cleanup_queue (
    id             INTEGER PRIMARY KEY,
    thread_id      TEXT NOT NULL,
    target_root_id TEXT NOT NULL REFERENCES roots(root_id),   -- workspace root, or kind='external' when outside it
    target_rel     TEXT NOT NULL,
    root_kind      TEXT NOT NULL,                  -- which FILE_STORES entry queued it (deletion category)
    attempts       INTEGER NOT NULL DEFAULT 0,
    last_error     TEXT,
    created_at     TEXT NOT NULL,
    UNIQUE (thread_id, target_root_id, target_rel, root_kind)
) STRICT;

-- writer: repos/deletion.py   (tombstone: id only, kept for good)
CREATE TABLE deleted_threads (
    thread_id    TEXT PRIMARY KEY,
    deleted_at   TEXT NOT NULL,
    refused_json TEXT CHECK (refused_json IS NULL OR json_valid(refused_json))
) STRICT;
