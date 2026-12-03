"""Tests for the DatasetKind taxonomy and ensure_dataset_node typing."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.models import (
    DATASET_KIND_SPEC,
    infer_dataset_kind_from_path,
    validate_dataset_kind_paths,
)


class TestValidateDatasetKindPaths:
    def test_deconv_result_reorders_paths(self) -> None:
        kind, paths = validate_dataset_kind_paths(
            "deconv_result",
            ["/x/sample_ms2.feature", "/x/sample_ms2.msalign"],
        )
        assert kind == "deconv_result"
        # msalign must come first per slot order, regardless of input order.
        assert paths == ["/x/sample_ms2.msalign", "/x/sample_ms2.feature"]

    def test_promex_result_orders_pbf_first(self) -> None:
        _, paths = validate_dataset_kind_paths(
            "promex_result",
            ["/x/sample.ms1ft", "/x/sample.pbf"],
        )
        assert paths == ["/x/sample.pbf", "/x/sample.ms1ft"]

    def test_stem_mismatch_rejects(self) -> None:
        with pytest.raises(ValueError, match="share a stem"):
            validate_dataset_kind_paths(
                "deconv_result",
                ["/x/a_ms2.msalign", "/x/b_ms2.feature"],
            )

    def test_wrong_file_count_rejects(self) -> None:
        with pytest.raises(ValueError, match="requires 2 files"):
            validate_dataset_kind_paths("promex_result", ["/x/only.pbf"])

    def test_wrong_extension_rejects(self) -> None:
        with pytest.raises(ValueError, match="missing file for slot"):
            validate_dataset_kind_paths("raw", ["/x/a.mzML"])

    def test_deconv_result_rejects_ms1_pair(self) -> None:
        # MS1 deconvolution products are valid TopFD outputs but TopPIC
        # can't consume them — locking the slot suffix to ``_ms2.*``
        # surfaces the wrong choice at upload time instead of at run time.
        with pytest.raises(ValueError, match="missing file for slot"):
            validate_dataset_kind_paths(
                "deconv_result",
                ["/x/sample_ms1.msalign", "/x/sample_ms1.feature"],
            )

    def test_unknown_kind_rejects(self) -> None:
        with pytest.raises(ValueError, match="unknown dataset_kind"):
            validate_dataset_kind_paths("bogus", ["/x/a.raw"])

    def test_single_slot_kinds_accept(self) -> None:
        for kind, path in [
            ("raw", "/x/a.RAW"),
            ("converted", "/x/a.mzML"),
            ("pbfgen_result", "/x/a.pbf"),
        ]:
            _, paths = validate_dataset_kind_paths(kind, [path])
            assert paths == [path]


class TestInferDatasetKind:
    @pytest.mark.parametrize("path,expected", [
        ("/x/a.mzML", "converted"),
        ("/x/a.mzXML", "converted"),
        ("/x/a.raw", "raw"),
        ("/x/a.RAW", "raw"),
        ("/x/a.wiff", "raw"),
        ("/x/a.msalign", "deconv_result"),
        ("/x/a.pbf", "pbfgen_result"),
        ("/x/a.ms1ft", "promex_result"),
        # Unknown extensions are conservatively tagged raw — combined with
        # the empty fallback in tool-compat this prevents derivation.
        ("/x/a.fasta", "raw"),
        ("/x/a.fa", "raw"),
    ])
    def test_inference(self, path: str, expected: str) -> None:
        assert infer_dataset_kind_from_path(path) == expected


class TestDatasetKindSpec:
    def test_producing_tool_alignment(self) -> None:
        # Sanity: the producing_tool values match the upload taxonomy
        # described in the design (deconv → topfd, pbfgen → pbfgen,
        # promex → promex; raw / converted have no producing tool).
        assert DATASET_KIND_SPEC["raw"].producing_tool is None
        assert DATASET_KIND_SPEC["converted"].producing_tool is None
        assert DATASET_KIND_SPEC["deconv_result"].producing_tool == "topfd"
        assert DATASET_KIND_SPEC["pbfgen_result"].producing_tool == "pbfgen"
        assert DATASET_KIND_SPEC["promex_result"].producing_tool == "promex"


class TestEnsureDatasetNodeKind:
    """End-to-end: ensure_dataset_node persists kind + producing_tool."""

    def test_typed_upload_persists_kind(self, tmp_path) -> None:
        async def run() -> None:
            store = await make_job_store(tmp_path)
            await seed_thread(store, "thread-1")
            node_id = await store.ensure_dataset_node(
                "/x/sample_ms2.msalign",
                "thread-1",
                kind="deconv_result",
                extra_paths=["/x/sample_ms2.feature"],
            )
            node = await store.get_node(node_id)
            assert node is not None
            assert node.status == "DATASET"
            assert node.metadata["dataset_kind"] == "deconv_result"
            assert node.metadata["producing_tool"] == "topfd"
            # Both paths must be present in output_files.
            assert "/x/sample_ms2.msalign" in node.output_files
            assert "/x/sample_ms2.feature" in node.output_files
            await store.close()
        asyncio.run(run())

    def test_legacy_path_infers_kind(self, tmp_path) -> None:
        async def run() -> None:
            store = await make_job_store(tmp_path)
            await seed_thread(store, "thread-1")
            node_id = await store.ensure_dataset_node(
                "/x/sample.mzML", "thread-1",
            )
            node = await store.get_node(node_id)
            assert node is not None
            # Legacy callers don't pass kind — backend infers from extension.
            assert node.metadata["dataset_kind"] == "converted"
            assert node.metadata["producing_tool"] is None
            await store.close()
        asyncio.run(run())

    def test_idempotent_per_primary_path(self, tmp_path) -> None:
        async def run() -> None:
            store = await make_job_store(tmp_path)
            await seed_thread(store, "thread-1")
            n1 = await store.ensure_dataset_node(
                "/x/a.mzML", "thread-1",
                kind="converted",
            )
            n2 = await store.ensure_dataset_node(
                "/x/a.mzML", "thread-1",
                kind="converted",
            )
            assert n1 == n2
            await store.close()
        asyncio.run(run())

    def test_same_path_different_kind_gets_distinct_nodes(self, tmp_path) -> None:
        # A .pbf file can legitimately be either a PbfGen result (used
        # to derive promex) or part of a ProMex result bundle (used to
        # derive mspathfindert). Dedup is now (path, thread, kind) so
        # both registrations succeed and the user gets two separate
        # DATASET tabs.
        async def run() -> None:
            store = await make_job_store(tmp_path)
            await seed_thread(store, "thread-1")
            pbf_only, c1 = await store.ensure_dataset_node(
                "/x/sample.pbf", "thread-1",
                kind="pbfgen_result", return_created=True,
            )
            pbf_paired, c2 = await store.ensure_dataset_node(
                "/x/sample.pbf", "thread-1",
                kind="promex_result",
                extra_paths=["/x/sample.ms1ft"],
                return_created=True,
            )
            assert c1 is True and c2 is True
            assert pbf_only != pbf_paired
            n_pbf = await store.get_node(pbf_only)
            n_promex = await store.get_node(pbf_paired)
            assert n_pbf.metadata["dataset_kind"] == "pbfgen_result"
            assert n_promex.metadata["dataset_kind"] == "promex_result"
            # Re-upload as pbfgen_result is still idempotent.
            again, c3 = await store.ensure_dataset_node(
                "/x/sample.pbf", "thread-1",
                kind="pbfgen_result", return_created=True,
            )
            assert again == pbf_only
            assert c3 is False
            await store.close()
        asyncio.run(run())

    def test_auto_detects_msalign_feature_sibling(self, tmp_path) -> None:
        # Agent auto-mint case: a TopPIC call ships only the primary
        # ``_ms2.msalign`` path. Without sibling scan the resulting
        # DATASET would render a one-file tile in the panel; the
        # feature file is critical for downstream rendering and stays
        # in output_files instead of being recomputed at child time.
        msalign = tmp_path / "sample_ms2.msalign"
        feature = tmp_path / "sample_ms2.feature"
        msalign.write_text("ms2 align")
        feature.write_text("ms2 feature")
        async def run() -> None:
            store = await make_job_store(tmp_path)
            await seed_thread(store, "thread-1")
            node_id = await store.ensure_dataset_node(
                str(msalign), "thread-1",  # no kind / extras → legacy path
            )
            node = await store.get_node(node_id)
            assert node.metadata["dataset_kind"] == "deconv_result"
            assert node.metadata["producing_tool"] == "topfd"
            assert str(msalign) in node.output_files
            assert str(feature) in node.output_files
            await store.close()
        asyncio.run(run())

    def test_auto_detects_pbf_ms1ft_sibling(self, tmp_path) -> None:
        pbf = tmp_path / "sample.pbf"
        ms1ft = tmp_path / "sample.ms1ft"
        pbf.write_text("pbf")
        ms1ft.write_text("ms1ft")
        async def run() -> None:
            store = await make_job_store(tmp_path)
            await seed_thread(store, "thread-1")
            node_id = await store.ensure_dataset_node(
                str(pbf), "thread-1",
            )
            node = await store.get_node(node_id)
            assert node.metadata["dataset_kind"] == "promex_result"
            assert str(pbf) in node.output_files
            assert str(ms1ft) in node.output_files
            await store.close()
        asyncio.run(run())

    def test_pbf_without_sibling_stays_pbfgen(self, tmp_path) -> None:
        # A bare .pbf with no .ms1ft next to it stays pbfgen_result
        # rather than getting incorrectly promoted to promex_result.
        pbf = tmp_path / "sample.pbf"
        pbf.write_text("pbf")
        async def run() -> None:
            store = await make_job_store(tmp_path)
            await seed_thread(store, "thread-1")
            node_id = await store.ensure_dataset_node(
                str(pbf), "thread-1",
            )
            node = await store.get_node(node_id)
            assert node.metadata["dataset_kind"] == "pbfgen_result"
            assert node.output_files == [str(pbf)]
            await store.close()
        asyncio.run(run())

    def test_explicit_kind_skips_auto_detect(self, tmp_path) -> None:
        # When caller supplies kind, sibling scan must not override
        # extras — typed uploads carry the canonical list already.
        msalign = tmp_path / "sample_ms2.msalign"
        feature = tmp_path / "sample_ms2.feature"
        msalign.write_text("a"); feature.write_text("b")
        async def run() -> None:
            store = await make_job_store(tmp_path)
            # Explicit raw kind — auto-detect would normally promote
            # to deconv_result, but the caller's intent wins.
            await seed_thread(store, "thread-1")
            node_id = await store.ensure_dataset_node(
                str(msalign), "thread-1",
                kind="raw",
            )
            node = await store.get_node(node_id)
            assert node.metadata["dataset_kind"] == "raw"
            assert node.output_files == [str(msalign)]
            await store.close()
        asyncio.run(run())

    def test_return_created_flag(self, tmp_path) -> None:
        # Distinguishes "new DATASET" from "idempotent hit on existing
        # DATASET" so the upload UI can surface the right message
        # ("added" vs "switched to existing tab"). Without this the
        # frontend can't tell duplicate uploads from fresh ones.
        async def run() -> None:
            store = await make_job_store(tmp_path)
            await seed_thread(store, "thread-1")
            n1, created1 = await store.ensure_dataset_node(
                "/x/a.mzML", "thread-1",
                kind="converted", return_created=True,
            )
            assert created1 is True
            n2, created2 = await store.ensure_dataset_node(
                "/x/a.mzML", "thread-1",
                kind="converted", return_created=True,
            )
            assert n1 == n2
            assert created2 is False
            await store.close()
        asyncio.run(run())
