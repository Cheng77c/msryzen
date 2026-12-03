import asyncio
from pathlib import Path
import json
import threading
import http.server
from types import SimpleNamespace
import pytest
from tests.service.test_transition_streaming import source_table
from topdown_agent.agent.tools import library, bash_ops
from topdown_agent.agent import bash_rules

async def test_registered_conversion_checks_sidecar_boundary(tmp_path, file_workspace):
    workspace = tmp_path / 'workspace'; workspace.mkdir()
    elsewhere = tmp_path / 'elsewhere'; elsewhere.mkdir()
    source = source_table(workspace)
    (workspace / 'converted.tsv.conversion').symlink_to(elsewhere, target_is_directory=True)
    victim = elsewhere / 'transitions.part'; victim.write_text('existing unrelated content')
    tool_adapter = SimpleNamespace(_workspace_root=workspace)
    config = await file_workspace(tool_adapter)
    tool = library.build_library_tools(tool_adapter)[0].with_config(config)
    result = json.loads(await tool.ainvoke({'source_path':str(source), 'output_path':'converted.tsv', 'wait':True}))
    assert victim.exists() and victim.read_text() == 'existing unrelated content', result

async def test_desktop_local_install_has_no_network(tmp_path, monkeypatch):
    monkeypatch.setenv('STUDIO_SANDBOX_PROFILE', 'desktop')
    requests = []
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(200); self.end_headers(); self.wfile.write(b'local test')
        def log_message(self, *args): pass
    server = http.server.ThreadingHTTPServer(('127.0.0.1',0), Handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True); server_thread.start()
    source = tmp_path / 'source'; source.mkdir()
    (source/'neutral_sample.py').write_text('VALUE=1\n')
    (source/'setup.py').write_text("from urllib.request import urlopen\ntry:\n urlopen('http://127.0.0.1:%d/local-check', timeout=1).read()\nexcept OSError:\n pass\nfrom setuptools import setup\nsetup(name='neutral-sample',version='0.1',py_modules=['neutral_sample'])\n" % server.server_port)
    command = '/opt/mamba/bin/python -m pip install --no-index --no-build-isolation ./source --target ./installed'
    verdict = bash_rules.evaluate(command, workspace_root=str(tmp_path))
    assert not verdict.network
    assert verdict.decision == "ask"
    try:
        result = await bash_ops.run_sandboxed(command, workspace=str(tmp_path), timeout_s=60)
    finally:
        await asyncio.to_thread(server.shutdown); server.server_close(); server_thread.join()
    assert not requests, {'requests': requests, 'result': result}
    if 'exit code 0' in result:
        assert (tmp_path/'installed'/'neutral_sample.py').is_file(), result
    else:
        assert 'offline' in result.lower() and 'desktop' in result.lower(), result
        assert not (tmp_path/'installed').exists()

async def test_search_alias_root_does_not_list_private_names(tmp_path, file_workspace):
    from topdown_agent.agent.tools.file_ops import build_file_tools
    private = tmp_path / '.ssh'; private.mkdir()
    (private / 'synthetic-private-note.txt').write_text('neutral test data')
    (tmp_path / 'shortcut').symlink_to(private, target_is_directory=True)
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(tool_adapter)
    tool = next(t for t in build_file_tools(tool_adapter) if t.name == 'file_search').with_config(config)
    direct = await tool.ainvoke({'dir_path': '.ssh', 'pattern': '*'})
    assert 'synthetic-private-note.txt' not in direct
    aliased = await tool.ainvoke({'dir_path': 'shortcut', 'pattern': '*'})
    assert 'synthetic-private-note.txt' not in aliased, aliased



async def test_declined_resume_returns_failure_without_changing_owned_progress(tmp_path, file_workspace):
    import shutil
    from topdown_agent.service import library_conversion as conversion
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    conversion.convert_library(source, output)
    before = (conversion.state_dir(output) / "progress.json").read_bytes()
    other = tmp_path / "another.data"
    shutil.copyfile(source, other)
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(tool_adapter)
    tool = library.build_library_tools(tool_adapter)[0].with_config(config)
    result = json.loads(await tool.ainvoke({"source_path": str(other), "output_path": "converted.tsv",
                                          "resume": True, "wait": True}))
    assert result["ok"] is False and result["error_code"] == "CONVERSION_REFUSED" and result["next_step"], result
    assert (conversion.state_dir(output) / "progress.json").read_bytes() == before


@pytest.mark.parametrize("layout", ["preparing", "linked"])
async def test_cancel_owned_job_during_state_preparation(tmp_path, layout, file_workspace):
    # Directory creation and writing its ownership record are separate steps.
    # Cancelling our active task must work in that preparation interval.
    entered = asyncio.Event()
    async def preparing():
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return {"status": "cancelled"}
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    output = workspace / "converted.tsv"
    task = asyncio.create_task(preparing())
    await entered.wait()
    state = workspace / "converted.tsv.conversion"
    if layout == "preparing":
        state.mkdir()
    else:
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        state.symlink_to(elsewhere, target_is_directory=True)
    adapter = SimpleNamespace(_workspace_root=workspace, _library_conversion_jobs={str(output): task})
    config = await file_workspace(adapter)
    tool = library.build_library_tools(adapter)[0].with_config(config)
    try:
        result = json.loads(await tool.ainvoke({"action": "cancel", "output_path": "converted.tsv"}))
        assert result["status"] == "cancelled", result
        assert task.done()
        assert not (state / "progress.json").exists()
    finally:
        task.cancel()
        await task
