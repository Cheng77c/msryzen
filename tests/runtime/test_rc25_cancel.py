"""Read-only rc25 rc25: deterministic cancellation and queued-shard cases."""
import asyncio
import json
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread
from tests.runtime import test_dag_runner as helpers
from topdown_agent.runtime import resource_gate, run_records
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.run_naming import group_dirname

#: The conversation every write here belongs to (lineage needs a registered thread).
TH = "t-rc25-cancel"


class HeldService(helpers._FakeToolService):
    async def submit(self, tool, input_specs, output_dir, params=None):
        self.calls.append(tool)
        handle = helpers._FakeRunHandle(replace(
            self._results[tool], output_dir=output_dir,
            run_id="rc25-run", output_files=()))
        handle._done.clear()

        def cancel():
            handle._result = replace(handle._result, status="cancelled")
            handle._done.set()
            return True

        handle.cancel = cancel
        return handle


@pytest.mark.asyncio
async def test_cancelled_manifest_cannot_be_replaced_by_late_running_note(tmp_path, monkeypatch):
    monkeypatch.setattr(helpers, "_OUT", tmp_path)
    monkeypatch.setattr(resource_gate, "GATE", resource_gate.ResourceGate(cpus=4))
    store = await make_job_store(tmp_path)
    await seed_thread(store, TH)
    svc = HeldService()
    svc.set("diaumpire", helpers._result("diaumpire"))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    group = "rc25-cancel-group"
    template = helpers._Template("rc25-cancel", [helpers._Step("s", "diaumpire", {"threads": 1})], [])
    record = run_records.run_dir(tmp_path / group_dirname(template.id, group)) / "run.json"
    blocked, waiting, wrote = asyncio.Event(), asyncio.Event(), asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    real_write = run_records.write_run_manifest

    def write(base, manifest):
        if manifest["steps"][0]["status"] == "RUNNING" and not manifest.get("finished_at"):
            loop.call_soon_threadsafe(blocked.set)
            if not release.wait(15):
                raise RuntimeError("rc25 synchronization timed out")
            real_write(base, manifest)
            loop.call_soon_threadsafe(wrote.set)
        else:
            real_write(base, manifest)

    monkeypatch.setattr(run_records, "write_run_manifest", write)
    original_await = jm._await_node

    async def await_node(node_id):
        waiting.set()
        return await original_await(node_id)

    monkeypatch.setattr(jm, "_await_node", await_node)
    task = asyncio.create_task(submit_workflow(jm, template=template,
        raw_files=[str(tmp_path / "a.mzML")], fasta_path=None,
        output_root=tmp_path, job_group_id=group, thread_id=TH))
    jm.pipeline_tables.tasks[group] = task
    events = [asyncio.create_task(blocked.wait()), asyncio.create_task(waiting.wait())]
    try:
        done, _ = await asyncio.wait(events, timeout=10, return_when=asyncio.FIRST_COMPLETED)
        assert done, "workflow did not reach a submitted step"
        cancel = asyncio.create_task(jm.cancel_group(group, grace=1))
        # Hold the actual write across the cancellation deadline. The old
        # runner returns from cancellation while this write is still blocked.
        done, _ = await asyncio.wait({cancel}, timeout=2)
        before = json.loads(record.read_text()) if done else None
        release.set()
        result = await asyncio.wait_for(cancel, 5)
        if blocked.is_set():
            await asyncio.wait_for(wrote.wait(), 5)
        after = json.loads(record.read_text())
        print(json.dumps({"cancel": result, "before": before, "after": after}))
        if before is not None:
            assert before["steps"][0]["status"] == "CANCELLED"
        assert after["steps"][0]["status"] == "CANCELLED", after
        assert after.get("interrupted") == "cancelled", after
        assert after.get("finished_at"), after
    finally:
        release.set()
        for event in events:
            event.cancel()
        await asyncio.gather(*events, return_exceptions=True)
        await asyncio.gather(task, return_exceptions=True)
        await store.close()


