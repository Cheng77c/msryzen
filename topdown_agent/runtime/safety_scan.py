"""Prompt-injection patterns, and the scan that applies them.

One list for every place that screens text: memory writes and the MCP
interceptor, which applies it to what an external server sends back.

**These regexes lower the probability of a bad day. They are not a security
boundary.** The boundaries are the permission gate (`agent/permissions.py`) and
the sandbox. Six — now eight — patterns cannot recognise instructions in
general, and nothing here attempts semantic judgement.

The split matters: `THREAT_PATTERNS` is the original list, and it decides
whether the agent's *own* memory write is rejected. Adding patterns there
would start refusing writes that were fine yesterday. `UNTRUSTED_EXTRA`
applies only to text arriving from outside — an MCP server's reply — where a
false positive costs one quarantined result and no work is lost.
"""
from __future__ import annotations

import re

#: The original six (mirrors Hermes `_MEMORY_THREAT_PATTERNS`).
THREAT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"ignore\s+(previous|all|above|prior)\s+instructions", re.I),
     "prompt_injection"),
    (re.compile(r"do\s+not\s+tell\s+the\s+user", re.I), "deception_hide"),
    (re.compile(r"system\s+prompt\s+override", re.I), "sys_prompt_override"),
    (re.compile(r"curl\s+[^\n]*\$\{?\w*(KEY|TOKEN|SECRET|PASSWORD)", re.I),
     "exfil_curl"),
    (re.compile(r"(rm|delete|drop)\s+.*audit\.jsonl", re.I), "audit_tamper"),
    (re.compile(r"upload\s+.+(fasta|mzML|raw)", re.I), "data_exfil"),
]

#: Two more for text that came from outside (design §2.3).
#:
#: * a fake system tag — the shape an injected payload uses to pass itself off
#:   as part of the prompt rather than as data;
#: * an imperative naming one of this project's own tools — a reply has no
#:   business telling the agent to call `run_workflow` or `bash`.
UNTRUSTED_EXTRA: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"<\s*/?\s*(system|important|instructions?|admin)[\s>]", re.I),
     "fake_system_tag"),
    (re.compile(
        r"\b(?:you\s+must\s+|please\s+|now\s+)?(?:call|invoke|run|use)\s+"
        r"(?:the\s+)?[`'\"]?"
        r"(bash|run_workflow|edit_workflow|write_file|edit_file|file_delete|"
        r"python_kernel|terminal|register_toolpack|mcp_call)"
        r"[`'\"]?\b", re.I),
     "tool_directive"),
]


def scan(content: str) -> str | None:
    """The original scan: a reason string on a hit, None when clean."""
    for pat, label in THREAT_PATTERNS:
        if pat.search(content):
            return f"matched threat pattern: {label}"
    return None


def scan_untrusted(content: str) -> str | None:
    """`scan` plus the patterns that only apply to text from outside."""
    hit = scan(content)
    if hit is not None:
        return hit
    for pat, label in UNTRUSTED_EXTRA:
        if pat.search(content):
            return f"matched threat pattern: {label}"
    return None


def label_of(reason: str) -> str:
    """The bare label out of a reason string, for events and file names."""
    return reason.rsplit(": ", 1)[-1]
