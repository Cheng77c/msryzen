"""Tests for shared runtime secret detection."""
from __future__ import annotations

import pytest

from topdown_agent.runtime import secret_scan


@pytest.mark.parametrize(
    "payload",
    [
        "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQ\n-----END PRIVATE KEY-----",
        "-----BEGIN RSA PRIVATE KEY-----\nTRUNCATEDPAYLOAD0001",
        "-----BEGIN EC PRIVATE KEY-----\nECPAYLOAD",
        "Authorization: Bearer FAKEBEARER0004",
        "Bearer my_secret_access_token_123",
        "sk-fake012345678901234567890",
        "ghp_fake012345678901234567890",
        "github_pat_fake012345678901234567890",
        "AKIAFAKE012345678901",
        "AIzaFakeKey12345678901234567890",
        "api_key=FAKE-ASSIGNMENT-001",
        "password: FAKEPASSWORD99",
        "db_pass=FAKEPASS88",
        "token: \"FAKETOKEN001\"",
        "--api-key FAKE-FLAG-SECRET",
        "--token=FAKEFLAGTOK",
        "license_key: ABCD-EFGH-1234",
    ],
)
def test_contains_secret_detects_sensitive_tokens(payload: str) -> None:
    """Reject keys, bearer credentials, PEM headers, and secret assignments."""
    assert secret_scan.contains_secret(payload) is not None


@pytest.mark.parametrize(
    "safe_text",
    [
        "Always report proteomics results at 1% FDR (proteoform and PrSM level).",
        "Use TopPIC -s 1 for database search with 10 ppm precursor tolerance.",
        "E. coli whole-cell lysate analyzed on Orbitrap Exploris 480.",
        "Swine plasma sample prefers English summary tables first.",
        "Variable modifications: Oxidation (M), Acetylation (N-term).",
        "key parameter is 10 ppm",
        "Key finding: 1% proteoform FDR yields 420 identifications.",
        "monkey liver",
        "academic license for MSFragger",
        "Secretome and secreted protein fractions were dried in vacuum.",
    ],
)
def test_contains_secret_allows_normal_proteomics_notes(safe_text: str) -> None:
    """Allow normal scientific prose without false positives."""
    assert secret_scan.contains_secret(safe_text) is None


def test_redact_and_unmasked_helpers_match_diagnostics_contract() -> None:
    """Preserve redaction and residual-secret check behavior."""
    redacted, count = secret_scan.redact_secrets("Authorization: Bearer FAKE123\nok")
    assert count >= 1
    assert "FAKE123" not in redacted
    assert secret_scan.has_unmasked_secret('password=FAKE0006***') is True
    assert secret_scan.has_unmasked_secret('password=***') is False
    assert secret_scan.has_unmasked_secret('token: "***"') is False
