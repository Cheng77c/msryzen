import pytest

from tests.api.conftest import api_client
from tests.api.test_demo_examples import ORDINARY, examples


@pytest.mark.parametrize("route", ["single", "batch"])
def test_existing_ordinary_node_cannot_delete_example_output(examples, route):
    from topdown_agent.api.deps import get_job_store
    from topdown_agent.runtime.models import NodeFact

    client, config, _, _ = examples
    output = config.parent / "example-workspace" / "earlier-output"
    output.mkdir()
    marker = output / "synthetic-result.txt"
    marker.write_text("original result\n", encoding="utf-8")
    store = get_job_store()

    async def seed():
        await store.ensure_lineage_root("ordinary-root", "/synthetic/input.mzML", thread_id=ORDINARY)
        await store.insert_node(NodeFact(node_id="ordinary-existing", root_id="ordinary-root",
                                         parent_node_id=None, job_group_id=None, tool="synthetic",
                                         params={}, status="DRAFT", output_dir=str(output)))

    client.portal.call(seed)
    if route == "single":
        response = client.delete("/nodes/ordinary-existing", params={"thread_id": ORDINARY})
    else:
        response = client.post("/nodes/batch/delete", json={"node_ids": ["ordinary-existing"],
                                                            "thread_id": ORDINARY})
    print("route:", route, "status:", response.status_code, "response:", response.json(),
          "example output remains:", output.exists(), "marker remains:", marker.exists())
    assert response.status_code == 403 and marker.exists()
