"""Pure, additive status projection for /dag-tab-status (DESIGN §1 A/B/C).

Legacy run=null and shard keys remain intact. For node-only history source is
on the envelope; for table-backed runs it is also on run. Each shard retains
its raw status and carries the same normalised group state/counts, avoiding a
synthetic base-step node that old clients would count twice.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import weakref
from collections import Counter, OrderedDict

from topdown_agent.runtime.run_table import SUMMARY_TO_STATE
from topdown_agent.service.result_checks import not_checked_verification, summarize_verifications

_LOG = logging.getLogger(__name__)
_warning_states: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def note_inconsistent(body: dict, scope: tuple) -> None:
    """Log changed inconsistent views once; loops own a bounded polling history."""
    states = _warning_states.setdefault(asyncio.get_running_loop(), OrderedDict())
    if not body.get('inconsistent'):
        states.pop(scope, None)
        return
    signature = (body['run']['job_group_id'], body['state_rev'])
    previous = states.get(scope)
    states[scope] = signature
    states.move_to_end(scope)
    if len(states) > 1024:
        states.popitem(last=False)
    if previous != signature:
        _LOG.warning('Completed run %s has failed non-excluded steps', body['run']['job_group_id'])


def valid_plan(plan: dict) -> dict:
    """Malformed containers supply no plan; malformed step entries are ignored."""
    if (not isinstance(plan, dict) or not isinstance(plan.get('steps', []), list)
            or not isinstance(plan.get('samples', {}), dict)):
        return {}
    return {**plan, 'steps': [s for s in plan.get('steps', [])
                            if isinstance(s, dict) and isinstance(s.get('step_id'), str)
                            and s['step_id']]}

NODE_STATES = {'DRAFT': 'not_run', 'PENDING': 'queued', 'RUNNING': 'running',
               'CANCEL_REQUESTED': 'cancelling', 'COMPLETED': 'completed',
               'FAILED': 'failed', 'CANCELLED': 'cancelled'}
RUN_STATES = {'QUEUED': 'queued', 'RUNNING': 'running', 'CANCEL_REQUESTED': 'cancelling',
              'NEEDS_DECISION': 'needs_decision', 'INTERRUPTED': 'interrupted',
              'COMPLETED': 'completed', 'FAILED': 'failed', 'CANCELLED': 'cancelled'}


def shard_key(key: str) -> tuple[str, str] | None:
    if not isinstance(key, str) or not key:
        return None
    base, sep, shard = key.partition('[')
    return (base, shard[:-1]) if base and sep and shard.endswith(']') else None


def aggregate(states: list[str], *, shards: bool = False) -> str:
    if not states:
        return 'idle'
    if any(s in ('running', 'queued') for s in states):
        return 'running'
    if 'failed' in states:
        return 'failed'
    if all(s == 'completed' for s in states):
        return 'completed'
    if shards and set(states) == {'completed', 'not_run'}:
        return 'partial'
    # Table-external combinations stay explicit, never silently "completed".
    for state in ('unknown', 'cancelling', 'cancelled', 'skipped', 'not_run'):
        if state in states:
            return state
    return 'unknown'


def _apply_shard_group(
    keys: list[str], steps: dict, active: dict[str, str], *, group_state: str, counts: dict,
) -> None:
    for key in keys:
        steps[key]['state'] = group_state
        steps[key]['shards'] = counts
    completed_keys = [k for k in keys if active.get(k) == 'completed']
    if not completed_keys or not any('verification' in steps[k] for k in completed_keys):
        return
    items = [
        (
            k,
            steps[k]['verification']
            if 'verification' in steps[k]
            else not_checked_verification('completed shard has no verification record', step=k),
        )
        for k in completed_keys
    ]
    if (group_ver := summarize_verifications(items)) is not None:
        for key in keys:
            steps[key]['verification'] = group_ver


def project(steps: dict, run: dict | None, summary: dict | None, *, closed: bool,
            plan: dict, excluded: set[str], excluded_steps: set[str]) -> dict:
    plan = valid_plan(plan)
    active = {}
    groups: dict[str, list[str]] = {}
    for key, step in steps.items():
        raw = step['status']
        mapping = NODE_STATES if step['node_id'] is not None else {
            'SUBMIT_FAILED': 'failed', 'SKIPPED': 'skipped'}
        if raw == 'DRAFT' and step['node_id'] is None and step['error_code'] is None:
            mapping = {'DRAFT': 'not_run'}
        step['state'] = mapping.get(raw, 'unknown')
        step.setdefault('reused', False)
        if step['state'] == 'unknown':
            step['raw'] = raw
        if step.get('error_message'):
            step['reason'] = step['error_message']
        if step.get('stale_reasons'):
            step['stale'] = True
        shard = shard_key(key)
        if shard:
            groups.setdefault(shard[0], []).append(key)
        placeholder = step['node_id'] is None and raw == 'DRAFT' and step['error_code'] is None
        if not placeholder and key not in excluded_steps and (not shard or shard[1] not in excluded):
            active[key] = step['state']
    for base, keys in groups.items():
        states = [active[k] for k in keys if k in active]
        count = Counter(states)
        known = False
        total = len(states)
        specs = {s.get('step_id'): s for s in plan.get('steps', []) if isinstance(s, dict)}
        spec = specs.get(base, {})
        enabled = (plan.get('samples') or {}).get('enabled')
        # Only a sample-mapped step has a cardinality frozen in this snapshot.
        # Dynamic map_over outputs cannot be inferred from raw input count.
        if spec.get('map_over') == 'samples' and isinstance(enabled, list):
            known = True
            total = len(set(enabled) - excluded)
        counts = {'total': total, 'total_known': known,
                  **{s: count[s] for s in ('completed', 'failed', 'running', 'queued', 'cancelled')}}
        group_state = aggregate(states + ['not_run'] * max(0, total - len(states)), shards=True)
        _apply_shard_group(keys, steps, active, group_state=group_state, counts=counts)
    result = {'steps': steps, 'run': run, 'tab_closed': closed}
    if closed:
        state = 'closed'
    elif run:
        state = RUN_STATES.get(run['state'], 'unknown')
        if state == 'unknown':
            result['raw'] = run['state']
        if state == 'completed' and 'failed' in active.values():
            result['inconsistent'] = True
    elif summary is not None:
        raw = summary.get('aggregate_status')
        state = RUN_STATES.get(SUMMARY_TO_STATE.get(raw), 'unknown')
        if state == 'unknown':
            result['raw'] = raw
    else:
        state = aggregate(list(active.values()))
        if active:
            result['source'] = 'nodes'
    if state == 'failed':
        reason = next((s.get('reason') for k, s in steps.items()
                       if active.get(k) == 'failed' and s.get('reason')), None)
        if reason:
            result['reason'] = reason
    result['tab_state'] = state
    payload = {'tab_state': state, 'tab_closed': closed,
               'steps': {k: {f: s[f] for f in ('state', 'shards', 'verification') if f in s} for k, s in steps.items()},
               'run': {k: run.get(k) for k in ('state', 'rev', 'decision')} if run else None}
    result['state_rev'] = hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()[:16]
    return result
