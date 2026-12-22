import json

import faiss
import numpy as np
import pytest

from src.audio_classification import search


@pytest.fixture
def export():
    return {
        "embeddings": np.eye(4, 512, dtype=np.float32),
        "track_ids": np.array([43, 7, 85, 32]),
        "artist_ids": np.array([1, 1, 2, 3]),
        "labels": np.array([0, 1, 1, 0]),
        "genres": np.array(["Jazz", "Rock"]),
        "splits": np.array(["training", "training", "validation", "test"]),
    }


def test_load_export_keeps_genre_lookup_separate(tmp_path, export):
    path = tmp_path / "vectors.npz"
    np.savez(path, **export)
    loaded = search.load_embedding_export(path)
    for key in export:
        np.testing.assert_array_equal(loaded[key], export[key])


@pytest.mark.parametrize(
    ("field", "values", "message"),
    [
        ("track_ids", [43, 7, 7, 32], "unique"),
        ("track_ids", [1.5, 2, 3, 4], "integers"),
        ("artist_ids", [1, 1, 1, 3], "training and validation"),
        ("artist_ids", [1, 1, 2, 1], "training and test"),
        ("artist_ids", [1, 1, 2, 2], "validation and test"),
        ("labels", [[0], [1], [1], [0]], "aligned"),
        ("labels", [0, 1, 2, 0], "genre-name mapping"),
        ("genres", ["Jazz", "Jazz"], "unique"),
        ("splits", ["training", "other", "validation", "test"], "exactly"),
        ("embeddings", np.eye(4, 5), "512"),
        ("embeddings", np.full((4, 512), np.nan), "finite"),
        ("embeddings", np.zeros((4, 512)), "normalized"),
    ],
)
def test_invalid_exports_fail_before_indexing(tmp_path, export, field, values, message):
    path = tmp_path / "vectors.npz"
    export[field] = np.asarray(values)
    np.savez(path, **export)
    with pytest.raises(ValueError, match=message):
        search.load_embedding_export(path)


@pytest.fixture
def gallery():
    return np.array([[2, 0], [0, 3], [-1, 0]], dtype=np.float32), np.array([73, 4, 52])


def test_cosine_search_preserves_fma_ids(gallery):
    index = search.build_faiss_index(*gallery, index_type="flat")
    ids, scores = search.search_faiss_index(index, [[4, 3]], 3)
    np.testing.assert_array_equal(ids, [[73, 4, 52]])
    np.testing.assert_allclose(scores, [[0.8, 0.6, -0.8]], atol=1e-6)
    with pytest.raises(ValueError, match="zero-length"):
        search.search_faiss_index(index, [[0, 0]], 1)
    with pytest.raises(ValueError, match="index size"):
        search.search_faiss_index(index, [[0, 1]], 4)
    with pytest.raises(TypeError, match="HNSW"):
        search.set_hnsw_search_effort(index, 32)


def test_each_cutoff_gets_its_own_search_and_timings(gallery, monkeypatch):
    index = search.build_faiss_index(*gallery, index_type="flat")
    calls = []
    elapsed = 0
    original_search = index.search

    def timed_search(batch, k):
        nonlocal elapsed
        assert batch.shape == (1, 2)
        calls.append(k)
        elapsed += k / 1000
        return original_search(batch, k)

    monkeypatch.setattr(index, "search", timed_search)
    monkeypatch.setattr(search, "perf_counter", lambda: elapsed)
    result = search.evaluate_faiss_index(
        index,
        [[1, 0], [0, 1]],
        [0, 1],
        gallery[1],
        [0, 1, 0],
        ["Jazz", "Rock"],
        (1, 2),
        warmup=1,
        repeats=3,
    )
    assert calls == [1] * 7 + [2] * 7
    assert len(result["per_query"]) == 4
    for row in result["metrics"]:
        k = row["k"]
        assert row["timed_searches"] == 6
        assert row["search_p50_ms"] == pytest.approx(k)
        assert row["search_p95_ms"] == pytest.approx(k)
        assert result["by_k"][k]["neighbor_ids"].shape == (2, k)
    assert result["metrics"][0]["precision_at_k"] == 1
    assert result["metrics"][0]["recall_at_k"] == 0.75
    assert result["metrics"][1]["precision_at_k"] == 0.5


def test_tuning_wrapped_hnsw_after_roundtrip(tmp_path, gallery):
    path = tmp_path / "index.faiss"
    index = search.build_faiss_index(*gallery, hnsw_m=4, ef_construction=16)
    search.save_faiss_index(index, path, {"embedding_sha256": "source"})
    loaded, info = search.load_faiss_index(
        path, embedding_sha256="source", gallery_track_ids=gallery[1]
    )
    assert info["index_bytes"] == path.stat().st_size
    assert info["parameters"]["hnsw_m"] == 4
    args = ([[1, 0]], [0], gallery[1], [0, 1, 0], ["Jazz", "Rock"], (1, 2))
    with pytest.raises(ValueError, match="exact neighbor"):
        search.evaluate_faiss_index(loaded, *args)
    tuned = search.tune_hnsw_search_effort(
        loaded,
        (8, 16),
        *args,
        {1: np.array([[73]]), 2: np.array([[73, 4]])},
        target_k=2,
        target_ann_recall=0.95,
        warmup=0,
        repeats=2,
    )
    assert tuned["target_met"]
    assert tuned["selected_metrics"]["ann_recall_at_k"] == 1
    assert all(row["timed_searches"] == 2 for row in tuned["metrics"])
    selected = tuned["selected_ef_search"]
    assert faiss.downcast_index(loaded.index).hnsw.efSearch == selected
    search.save_faiss_index(loaded, path, info)
    _, saved = search.load_faiss_index(path)
    assert saved["parameters"]["ef_search"] == selected


def test_reject_stale_export_swapped_ids_and_modified_index(tmp_path, gallery):
    index = search.build_faiss_index(*gallery, index_type="flat")
    path = tmp_path / "flat.faiss"
    manifest = search.save_faiss_index(index, path, {"embedding_sha256": "old"})
    with pytest.raises(ValueError, match="export fingerprint"):
        search.load_faiss_index(path, embedding_sha256="new")
    with pytest.raises(ValueError, match="gallery IDs"):
        search.load_faiss_index(path, gallery_track_ids=gallery[1][::-1])
    metadata = json.loads(manifest.read_text())
    metadata["gallery_track_ids"].reverse()
    manifest.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="gallery_track_ids"):
        search.load_faiss_index(path)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="index fingerprint"):
        search.load_faiss_index(path)


def test_failures_diversify_ties_and_preserve_missing_slots():
    ids = np.array([[52, -1]] * 4)
    gallery = (
        np.array([73, 4, 52]),
        np.array([0, 1, 2]),
        np.array(["Jazz", "Rock", "Pop"]),
    )
    per_query = search.genre_retrieval_metrics(ids, [0, 0, 0, 1], *gallery, (2,))
    result = {
        "per_query": per_query,
        "by_k": {2: {"neighbor_ids": ids, "scores": np.ones(ids.shape)}},
    }
    rows = search.retrieval_failure_rows(
        result, 2, np.array([1, 2, 3, 4]), np.array([8, 8, 9, 10]), *gallery
    )
    assert [row["query_track_id"] for row in rows[::2]] == [1, 4, 3]
    assert rows[0]["neighbor_genre"] == "Pop"
    assert rows[1]["neighbor_track_id"] is None
    assert rows[1]["similarity_score"] is None
    assert search.ann_recall_at_k(ids[:1], [[52, 4]], 2)[0] == 0.5
    with pytest.raises(ValueError, match="outside the gallery"):
        search.genre_retrieval_metrics([[999]], [0], *gallery, (1,))


def test_rank_metrics_reward_early_hits_and_normalize_by_available_tracks():
    rows = search.genre_retrieval_metrics(
        [[10, 30, 20], [30, 10, 20], [30, 10, 20]],
        [0, 0, 1],
        [10, 20, 30],
        [0, 0, 1],
        ["Jazz", "Pop"],
        (3,),
    )
    early, late, perfect = rows
    assert early["ap_at_k"] == pytest.approx((1 + 2 / 3) / 2)
    assert late["ap_at_k"] == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert early["ndcg_at_k"] == pytest.approx((1 + 1 / 2) / (1 + 1 / np.log2(3)))
    assert early["ndcg_at_k"] > late["ndcg_at_k"]
    assert perfect["ap_at_k"] == perfect["ndcg_at_k"] == 1
    assert perfect["precision_at_k"] == pytest.approx(1 / 3)


def test_seeded_random_baseline_uses_unique_gallery_tracks(gallery):
    args = ([0, 0, 1], gallery[1], [0, 1, 0], ["Jazz", "Rock"], (1, 3))
    result = search.random_retrieval_baseline(*args, seed=3)
    again = search.random_retrieval_baseline(*args, seed=3)
    np.testing.assert_array_equal(result["neighbor_ids"], again["neighbor_ids"])
    for ranking in result["neighbor_ids"]:
        assert set(ranking) == set(gallery[1])
    assert "search_p50_ms" not in result["metrics"][0]
    assert "ann_recall_at_k" not in result["metrics"][0]
    rows = [r for r in result["per_query"] if r["k"] == 3]
    assert result["metrics"][1]["map_at_k"] == pytest.approx(
        np.mean([r["ap_at_k"] for r in rows])
    )
    assert result["metrics"][1]["genre_macro_precision_at_k"] == pytest.approx(0.5)


def test_global_selection_respects_cutoff_fidelity_and_exact_fallback():
    exact = {"k": 10, "ann_recall_at_k": 1.0, "search_p50_ms": 1.0}
    too_lossy = {"k": 10, "ann_recall_at_k": 0.94, "search_p50_ms": 0.1}
    fast = {"k": 10, "ann_recall_at_k": 0.95, "search_p50_ms": 0.3}
    rows = [exact, too_lossy, {**fast, "k": 5, "search_p50_ms": 0.01}]
    assert search.select_operating_point(rows, 10, 0.95) == exact
    assert search.select_operating_point([*rows, fast], 10, 0.95) == fast
    assert search.select_operating_point([*rows, fast], 10, 0.99) == exact
    assert (
        search.select_operating_point([{**fast, "search_p50_ms": 2}, exact], 10, 0.95)
        == exact
    )
