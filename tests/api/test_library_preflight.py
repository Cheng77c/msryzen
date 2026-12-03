"""Graph preflight carries uncertain library formats as advisory notes."""
from tests.api.conftest import select_workspace_for_test


def test_graph_preflight_notes_uncertain_parquet_library(api_client, tmp_path):
    select_workspace_for_test(api_client, "library-preflight", tmp_path)
    raw = tmp_path / "input.mzML"
    raw.write_text("<mzML></mzML>")
    library = tmp_path / "input.parquet"
    library.write_bytes(b"PAR1syntheticPAR1")
    result = api_client.post("/dag/preflight", json={
        "thread_id": "library-preflight",
        "steps": [{"step_id": "search", "tool": "diann",
                   "params": {"library_path": str(library)}}],
        "edges": [], "raw_paths": [str(raw)],
    })
    assert result.status_code == 200, result.json()
    report = result.json()
    assert report["valid"], report
    assert any(e["code"] == "INPUT_FORMAT_HINT" and "Parquet" in e["message"]
               for e in report["warnings"]), report
