"""Platform bootstrap check retained after Windows launcher removal."""
from __future__ import annotations


def test_the_bootstrap_no_longer_unlinks_an_open_file():
    """Windows cannot remove a file that is still open (kernel_host.py)."""
    from topdown_agent.service import kernel_host

    assert "os.unlink(" not in kernel_host._BOOTSTRAP
    assert "tempfile.TemporaryFile(" in kernel_host._BOOTSTRAP
