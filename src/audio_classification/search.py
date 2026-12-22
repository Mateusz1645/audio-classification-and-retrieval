"""FAISS utilities for cosine-similarity search over audio embeddings."""

import hashlib
import json
from itertools import combinations
from pathlib import Path
from time import perf_counter
from typing import Any

import faiss
import numpy as np


def file_sha256(path: str | Path) -> str:
    """Fingerprint a local embedding export or serialized index."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_embedding_export(path: str | Path) -> dict[str, np.ndarray]:
    """Validate notebook 03's track-aligned arrays and separate genre table."""
    required = {"embeddings", "track_ids", "labels", "genres", "artist_ids", "splits"}
    with np.load(path, allow_pickle=False) as archive:
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"Embedding export is missing arrays: {sorted(missing)}")
        data = {key: archive[key] for key in required}

    vectors = data["embeddings"]
    if vectors.ndim != 2 or not len(vectors) or vectors.shape[1] != 512:
        raise ValueError(
            f"Expected non-empty [tracks, 512] embeddings, got {vectors.shape}"
        )
    if not np.issubdtype(vectors.dtype, np.floating) or not np.isfinite(vectors).all():
        raise ValueError("Expected finite floating-point embeddings")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5, rtol=0):
        raise ValueError("Expected L2-normalized track embeddings")
    data["embeddings"] = np.ascontiguousarray(vectors, dtype=np.float32)

    for key in ("track_ids", "artist_ids", "labels", "splits"):
        values = data[key]
        if values.shape != (len(vectors),):
            raise ValueError(f"{key} must be a 1D array aligned with embeddings")
        if key != "splits":
            if not np.issubdtype(values.dtype, np.integer):
                raise ValueError(f"{key} must contain integers")
            data[key] = values.astype(np.int64, copy=False)
            if np.any(data[key] < 0):
                raise ValueError(f"{key} must contain non-negative integers")
    if len(np.unique(data["track_ids"])) != len(vectors):
        raise ValueError("Track IDs must be unique in the embedding export")

    genres = data["genres"].astype(str)
    if (
        genres.ndim != 1
        or not len(genres)
        or len(np.unique(genres)) != len(genres)
        or not all(name.strip() for name in genres)
    ):
        raise ValueError("Expected a 1D mapping of unique, non-empty genre names")
    if data["labels"].max() >= len(genres):
        raise ValueError("Track labels do not match the saved genre-name mapping")
    data["genres"] = genres

    splits = data["splits"].astype(str)
    names = ("training", "validation", "test")
    if set(splits) != set(names):
        raise ValueError("Expected exactly the training, validation and test splits")
    artists = {name: set(data["artist_ids"][splits == name]) for name in names}
    for first, second in combinations(names, 2):
        if artists[first] & artists[second]:
            raise ValueError(f"{first} and {second} splits share artists")
    data["splits"] = splits
    return data


def _unit_vectors(vectors: np.ndarray, name: str) -> np.ndarray:
    """Return a validated, contiguous float32 matrix with unit-length rows."""
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] == 0 or vectors.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D array")
    if not np.isfinite(vectors).all():
        raise ValueError(f"{name} contains non-finite values")

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError(f"{name} contains a zero-length vector")
    return np.ascontiguousarray(vectors / norms, dtype=np.float32)


def build_faiss_index(
    embeddings: np.ndarray,
    track_ids: np.ndarray,
    index_type: str = "hnsw",
    hnsw_m: int = 32,
    ef_construction: int = 200,
    ef_search: int = 64,
) -> faiss.Index:
    """Build a FAISS index using track IDs and cosine-equivalent inner product.

    Supported indexes are exact ``flat`` and approximate ``hnsw``. Embeddings
    are normalized on input, so larger inner-product scores indicate greater
    cosine similarity. Returned IDs are the supplied FMA track IDs.
    """
    vectors = _unit_vectors(embeddings, "embeddings")
    raw_ids = np.asarray(track_ids)
    if raw_ids.ndim != 1 or len(raw_ids) != len(vectors):
        raise ValueError("track_ids must be a 1D array aligned with embeddings")
    if not np.issubdtype(raw_ids.dtype, np.integer):
        raise ValueError("track_ids must contain integers")
    ids = np.ascontiguousarray(raw_ids, dtype=np.int64)
    if np.any(ids < 0):
        raise ValueError("track_ids must be non-negative")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("track_ids must be unique")

    if index_type == "flat":
        base_index = faiss.IndexFlatIP(vectors.shape[1])
    elif index_type == "hnsw":
        if hnsw_m < 2 or ef_construction < hnsw_m or ef_search < 1:
            raise ValueError("Invalid HNSW parameters")
        base_index = faiss.IndexHNSWFlat(
            vectors.shape[1], hnsw_m, faiss.METRIC_INNER_PRODUCT
        )
        base_index.hnsw.efConstruction = ef_construction
        base_index.hnsw.efSearch = ef_search
    else:
        raise ValueError("index_type must be 'flat' or 'hnsw'")

    index = faiss.IndexIDMap2(base_index)
    index.add_with_ids(vectors, ids)
    return index


def _base_index(index: faiss.Index) -> faiss.Index:
    """Recover the concrete FAISS type, including after index deserialization."""
    base_index = faiss.downcast_index(index)
    if isinstance(base_index, faiss.IndexIDMap2):
        base_index = faiss.downcast_index(base_index.index)
    return base_index


def set_hnsw_search_effort(index: faiss.Index, ef_search: int) -> None:
    """Set HNSW's query breadth; larger values usually improve recall and cost."""
    if ef_search < 1:
        raise ValueError("ef_search must be positive")
    base_index = _base_index(index)
    if not hasattr(base_index, "hnsw"):
        raise TypeError("index is not an HNSW index")
    base_index.hnsw.efSearch = ef_search


def search_faiss_index(
    index: faiss.Index, queries: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return neighbor track IDs and inner-product scores for each query."""
    if k < 1 or k > index.ntotal:
        raise ValueError(f"k must be between 1 and index size ({index.ntotal})")
    vectors = _unit_vectors(queries, "queries")
    if vectors.shape[1] != index.d:
        raise ValueError(
            f"Query dimension {vectors.shape[1]} does not match index dimension {index.d}"
        )
    scores, ids = index.search(vectors, k)
    return ids, scores


def benchmark_faiss_search(
    index: faiss.Index, queries: np.ndarray, k: int, warmup: int = 10, repeats: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Search one query at a time and return IDs, scores, and latency in ms.

    Return one ranking per query and one timing per call in repeat-major order.
    Timings exclude normalization, audio decoding and embedding inference.
    """
    if warmup < 0:
        raise ValueError("warmup must be non-negative")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    vectors = _unit_vectors(queries, "queries")
    if vectors.shape[1] != index.d:
        raise ValueError(
            f"Query dimension {vectors.shape[1]} does not match index dimension {index.d}"
        )
    if k < 1 or k > index.ntotal:
        raise ValueError(f"k must be between 1 and index size ({index.ntotal})")

    for query in vectors[:warmup]:
        index.search(query.reshape(1, -1), k)

    all_ids = np.empty((len(vectors), k), dtype=np.int64)
    all_scores = np.empty_like(all_ids, dtype=np.float32)
    latencies = np.empty((repeats, len(vectors)))
    for repeat in range(repeats):
        for position, query in enumerate(vectors):
            batch = query.reshape(1, -1)
            started = perf_counter()
            scores, ids = index.search(batch, k)
            latencies[repeat, position] = (perf_counter() - started) * 1000
            if repeat == 0:
                all_ids[position] = ids[0]
                all_scores[position] = scores[0]
    return all_ids, all_scores, latencies.ravel()


def ann_recall_at_k(
    candidate_ids: np.ndarray, reference_ids: np.ndarray, k: int
) -> np.ndarray:
    """Return per-query overlap with exact top-k neighbor IDs."""
    candidate_ids = np.asarray(candidate_ids)
    reference_ids = np.asarray(reference_ids)
    if candidate_ids.ndim != 2 or reference_ids.ndim != 2:
        raise ValueError("Neighbor IDs must be 2D arrays")
    if candidate_ids.shape[0] != reference_ids.shape[0]:
        raise ValueError("Candidate and reference query counts differ")
    if k < 1 or k > candidate_ids.shape[1] or k > reference_ids.shape[1]:
        raise ValueError("k exceeds the available neighbor results")

    per_query = []
    for candidate_row, reference_row in zip(candidate_ids, reference_ids):
        candidate_set = set(candidate_row[:k]) - {-1}
        reference_set = set(reference_row[:k]) - {-1}
        if len(reference_set) != k:
            raise ValueError("Exact search must supply k distinct valid neighbors")
        per_query.append(len(candidate_set & reference_set) / k)
    return np.asarray(per_query, dtype=np.float64)


def genre_retrieval_metrics(
    neighbor_ids: np.ndarray,
    query_labels: np.ndarray,
    gallery_track_ids: np.ndarray,
    gallery_labels: np.ndarray,
    genre_names: np.ndarray,
    k_values: tuple[int, ...],
) -> list[dict[str, Any]]:
    """Compute per-query precision/recall using genre as relevance proxy."""
    neighbor_ids = np.asarray(neighbor_ids)
    query_labels = np.asarray(query_labels)
    gallery_track_ids = np.asarray(gallery_track_ids)
    gallery_labels = np.asarray(gallery_labels)
    genre_names = np.asarray(genre_names).astype(str)
    if neighbor_ids.ndim != 2 or query_labels.shape != (len(neighbor_ids),):
        raise ValueError("Neighbor IDs and query labels do not align")
    if gallery_track_ids.ndim != 1 or gallery_track_ids.shape != gallery_labels.shape:
        raise ValueError("Gallery track IDs and labels do not align")
    if np.any((gallery_labels < 0) | (gallery_labels >= len(genre_names))):
        raise ValueError("Invalid gallery genre label")
    if len(set(gallery_track_ids.tolist())) != len(gallery_track_ids):
        raise ValueError("Gallery track IDs must be unique")
    if not k_values or any(k < 1 or k > neighbor_ids.shape[1] for k in k_values):
        raise ValueError("Each k must fit within the returned neighbor list")

    # Compute cumulative relevance once, so each metric uses the same ranking.
    label_by_id = dict(zip(gallery_track_ids.tolist(), gallery_labels.tolist()))
    label_by_id[-1] = -1  # FAISS pads incomplete results with missing neighbors.
    if not set(np.unique(neighbor_ids)).issubset(label_by_id):
        raise ValueError("Search returned a track ID outside the gallery")
    if np.any((query_labels < 0) | (query_labels >= len(genre_names))):
        raise ValueError("Invalid query genre label")
    relevant = np.bincount(gallery_labels, minlength=len(genre_names))[query_labels]
    if np.any(relevant == 0):
        missing = genre_names[query_labels[relevant == 0][0]]
        raise ValueError(f"No gallery tracks for query genre {missing}")

    ranks = np.arange(1, max(k_values) + 1)
    neighbor_labels = np.array(
        [
            [label_by_id[track] for track in neighbors[: len(ranks)]]
            for neighbors in neighbor_ids
        ]
    )
    hits = neighbor_labels == query_labels[:, None]
    cumulative = hits.cumsum(axis=1)
    precision_sum = (hits * cumulative / ranks).cumsum(axis=1)
    discounts = 1.0 / np.log2(ranks + 1)
    dcg = (hits * discounts).cumsum(axis=1)
    ideal = discounts.cumsum()
    rows = []
    for pos, label in enumerate(query_labels):
        for k in k_values:
            attainable = min(k, int(relevant[pos]))
            count = int(cumulative[pos, k - 1])
            rows.append(
                {
                    "query_position": pos,
                    "genre": str(genre_names[label]),
                    "k": k,
                    "precision_at_k": count / k,
                    "recall_at_k": count / int(relevant[pos]),
                    "ap_at_k": float(precision_sum[pos, k - 1] / attainable),
                    "ndcg_at_k": float(dcg[pos, k - 1] / ideal[attainable - 1]),
                }
            )
    return rows


def _summarize_relevance(rows: list[dict[str, Any]], k: int) -> dict[str, Any]:
    """Average over queries, then separately weight each genre equally."""
    groups = {}
    for row in rows:
        groups.setdefault(row["genre"], []).append(row)
    summary = {"k": k}
    for key in ("precision_at_k", "recall_at_k", "ap_at_k", "ndcg_at_k"):
        name = "map_at_k" if key == "ap_at_k" else key
        means = [np.mean([row[key] for row in group]) for group in groups.values()]
        summary[name] = float(np.mean([row[key] for row in rows]))
        summary[f"genre_macro_{name}"] = float(np.mean(means))
    return summary


def random_retrieval_baseline(
    query_labels: np.ndarray,
    gallery_track_ids: np.ndarray,
    gallery_labels: np.ndarray,
    genre_names: np.ndarray,
    k_values: tuple[int, ...],
    seed: int = 42,
) -> dict[str, Any]:
    """Sample a uniform ranking without replacement per query, sharing prefixes."""
    if not k_values or min(k_values) < 1 or max(k_values) > len(gallery_track_ids):
        raise ValueError("Each k must fit within the gallery")
    rng = np.random.default_rng(seed)
    ids = np.stack(
        [
            rng.choice(gallery_track_ids, size=max(k_values), replace=False)
            for _ in query_labels
        ]
    )
    rows = genre_retrieval_metrics(
        ids, query_labels, gallery_track_ids, gallery_labels, genre_names, k_values
    )
    return {
        "metrics": [
            _summarize_relevance([r for r in rows if r["k"] == k], k) for k in k_values
        ],
        "per_query": rows,
        "neighbor_ids": ids,
    }


def evaluate_faiss_index(
    index: faiss.Index,
    queries: np.ndarray,
    query_labels: np.ndarray,
    gallery_track_ids: np.ndarray,
    gallery_labels: np.ndarray,
    genre_names: np.ndarray,
    k_values: tuple[int, ...],
    exact_neighbor_ids: dict[int, np.ndarray] | np.ndarray | None = None,
    warmup: int = 10,
    repeats: int = 1,
) -> dict[str, Any]:
    """Measure each cutoff independently, including its ranking and latency.

    Pass exact results by cutoff to match tie handling. A single exact ranking
    with at least max(k_values) columns is also accepted for existing callers.
    """
    if not k_values or len(set(k_values)) != len(k_values):
        raise ValueError("Provide unique, non-empty k_values")
    if exact_neighbor_ids is None and not isinstance(
        _base_index(index), faiss.IndexFlatIP
    ):
        raise ValueError("Approximate evaluation requires exact neighbor IDs")

    metrics = []
    per_query = []
    by_k = {}
    for k in k_values:
        neighbor_ids, scores, latencies_ms = benchmark_faiss_search(
            index, queries, k, warmup=warmup, repeats=repeats
        )
        by_k[k] = {
            "neighbor_ids": neighbor_ids,
            "scores": scores,
            "latencies_ms": latencies_ms,
        }
        rows = genre_retrieval_metrics(
            neighbor_ids,
            query_labels,
            gallery_track_ids,
            gallery_labels,
            genre_names,
            (k,),
        )
        per_query.extend(rows)
        summary = _summarize_relevance(rows, k)
        reference = (
            exact_neighbor_ids[k]
            if isinstance(exact_neighbor_ids, dict)
            else exact_neighbor_ids
        )
        ann_recall = (
            1.0
            if reference is None
            else float(ann_recall_at_k(neighbor_ids, reference, k).mean())
        )
        metrics.append(
            {
                **summary,
                "ann_recall_at_k": ann_recall,
                "timed_searches": len(latencies_ms),
                "search_p50_ms": float(np.percentile(latencies_ms, 50)),
                "search_p95_ms": float(np.percentile(latencies_ms, 95)),
            }
        )
    return {
        "metrics": metrics,
        "per_query": per_query,
        "by_k": by_k,
        # Retain the original top-level fields for callers using the largest k.
        **by_k[max(k_values)],
    }


def select_operating_point(
    rows: list[dict[str, Any]], target_k: int, target_ann_recall: float
) -> dict[str, Any]:
    """Pick the fastest eligible row, breaking latency ties by ANN fidelity.

    Include the exact validation row for the final selection. For HNSW-only
    comparisons that miss the target, return the highest-recall fallback.
    """
    if not 0 <= target_ann_recall <= 1:
        raise ValueError("Target ANN recall must be between 0 and 1")
    candidates = [row for row in rows if row["k"] == target_k]
    if not candidates:
        raise ValueError("No validation measurements at the requested k")
    eligible = [r for r in candidates if r["ann_recall_at_k"] >= target_ann_recall]
    if eligible:
        return min(eligible, key=lambda r: (r["search_p50_ms"], -r["ann_recall_at_k"]))
    return max(candidates, key=lambda r: (r["ann_recall_at_k"], -r["search_p50_ms"]))


def tune_hnsw_search_effort(
    index: faiss.Index,
    ef_search_values: tuple[int, ...],
    queries: np.ndarray,
    query_labels: np.ndarray,
    gallery_track_ids: np.ndarray,
    gallery_labels: np.ndarray,
    genre_names: np.ndarray,
    k_values: tuple[int, ...],
    exact_neighbor_ids: dict[int, np.ndarray] | np.ndarray,
    target_k: int,
    target_ann_recall: float,
    warmup: int = 10,
    repeats: int = 1,
) -> dict[str, Any]:
    """Tune HNSW efSearch on supplied queries, selecting by ANN recall/latency."""
    if not ef_search_values or target_k not in k_values:
        raise ValueError("Provide efSearch values and a target k included in k_values")
    if not 0 <= target_ann_recall <= 1:
        raise ValueError("Target ANN recall must be between 0 and 1")
    results = {}
    rows = []
    for ef_search in sorted(set(ef_search_values)):
        set_hnsw_search_effort(index, ef_search)
        result = evaluate_faiss_index(
            index,
            queries,
            query_labels,
            gallery_track_ids,
            gallery_labels,
            genre_names,
            k_values,
            exact_neighbor_ids=exact_neighbor_ids,
            warmup=warmup,
            repeats=repeats,
        )
        results[ef_search] = result
        rows.extend(
            {"ef_search": ef_search, **metrics} for metrics in result["metrics"]
        )

    selected = select_operating_point(rows, target_k, target_ann_recall)
    selected_ef_search = int(selected["ef_search"])
    set_hnsw_search_effort(index, selected_ef_search)
    return {
        "selected_ef_search": selected_ef_search,
        "target_met": selected["ann_recall_at_k"] >= target_ann_recall,
        "selected_metrics": selected,
        "results": results,
        "metrics": rows,
    }


def retrieval_failure_rows(
    result: dict[str, Any],
    k: int,
    query_track_ids: np.ndarray,
    query_artist_ids: np.ndarray,
    gallery_track_ids: np.ndarray,
    gallery_labels: np.ndarray,
    genre_names: np.ndarray,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Report low precision queries with one artist each and genre-diverse ties.

    Emit one row per rank. Missing FAISS neighbors have empty metadata and score.
    """
    ranking = result["by_k"][k]
    neighbors = ranking["neighbor_ids"]
    if len(query_track_ids) != len(neighbors) or len(query_artist_ids) != len(
        neighbors
    ):
        raise ValueError("Query metadata must align with the rankings")
    genres = {
        int(track): str(genre_names[label])
        for track, label in zip(gallery_track_ids, gallery_labels, strict=True)
    }
    candidates = [
        row
        for row in result["per_query"]
        if row["k"] == k and row["precision_at_k"] < 1
    ]
    genre_counts = {}
    rows = []
    for _ in range(limit):
        if not candidates:
            break
        query = min(
            candidates,
            key=lambda row: (
                row["precision_at_k"],
                genre_counts.get(row["genre"], 0),
                int(query_track_ids[row["query_position"]]),
            ),
        )
        pos = query["query_position"]
        artist = int(query_artist_ids[pos])
        candidates = [
            row
            for row in candidates
            if query_artist_ids[row["query_position"]] != artist
        ]
        genre = query["genre"]
        genre_counts[genre] = genre_counts.get(genre, 0) + 1
        for rank, track in enumerate(neighbors[pos], start=1):
            rows.append(
                {
                    "query_track_id": int(query_track_ids[pos]),
                    "query_artist_id": artist,
                    "query_genre": genre,
                    "k": k,
                    "precision_at_k": query["precision_at_k"],
                    "rank": rank,
                    "neighbor_track_id": int(track) if track != -1 else None,
                    "neighbor_genre": genres[int(track)] if track != -1 else None,
                    "similarity_score": float(ranking["scores"][pos, rank - 1])
                    if track != -1
                    else None,
                }
            )
    return rows


def _index_metadata(index: faiss.Index) -> dict[str, Any]:
    """Read the actual index configuration and ID mapping for manifest checks."""
    if not isinstance(index, faiss.IndexIDMap2):
        raise ValueError("Expected an index mapped to FMA track IDs")
    base = _base_index(index)
    if base.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("Expected inner-product search")
    if isinstance(base, faiss.IndexHNSWFlat):
        family = "hnsw"
        parameters = {
            "hnsw_m": base.hnsw.nb_neighbors(1),
            "ef_construction": base.hnsw.efConstruction,
            "ef_search": base.hnsw.efSearch,
        }
    elif isinstance(base, faiss.IndexFlatIP):
        family = "flat"
        parameters = {}
    else:
        raise ValueError("Unsupported FAISS index type")
    return {
        "index_type": family,
        "parameters": parameters,
        "gallery_track_ids": faiss.vector_to_array(index.id_map).tolist(),
        "dimension": int(index.d),
        "indexed_vectors": int(index.ntotal),
        "similarity": "inner_product_on_l2_normalized_vectors",
        "id_semantics": "FMA track_id",
    }


def save_faiss_index(
    index: faiss.Index, index_path: str | Path, manifest: dict[str, Any]
) -> Path:
    """Save the FAISS index and a JSON manifest next to it."""
    index_path = Path(index_path)
    metadata = _index_metadata(index)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))

    saved_manifest = {
        **manifest,
        **metadata,
        "faiss_version": faiss.__version__,
        "index_file": index_path.name,
        "index_sha256": file_sha256(index_path),
        "index_bytes": index_path.stat().st_size,
    }
    manifest_path = index_path.with_suffix(index_path.suffix + ".json")
    manifest_path.write_text(
        json.dumps(saved_manifest, indent=2, allow_nan=False), encoding="utf-8"
    )
    return manifest_path


def load_faiss_index(
    index_path: str | Path,
    *,
    embedding_sha256: str | None = None,
    gallery_track_ids: np.ndarray | None = None,
) -> tuple[faiss.Index, dict[str, Any]]:
    """Check a local index against its manifest and optionally the current export."""
    index_path = Path(index_path)
    manifest_path = index_path.with_suffix(index_path.suffix + ".json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        embedding_sha256 is not None
        and manifest.get("embedding_sha256") != embedding_sha256
    ):
        raise ValueError("Embedding export fingerprint mismatch. Rebuild the index.")
    if gallery_track_ids is not None and not np.array_equal(
        gallery_track_ids, manifest.get("gallery_track_ids")
    ):
        raise ValueError("Index gallery IDs do not match the embedding export")
    if "index_sha256" in manifest or embedding_sha256 is not None:
        if manifest.get("index_sha256") != file_sha256(index_path):
            raise ValueError("FAISS index fingerprint mismatch")
    index = faiss.read_index(str(index_path))
    expected = _index_metadata(index)
    expected["index_file"] = index_path.name
    if "index_bytes" in manifest:
        expected["index_bytes"] = index_path.stat().st_size
    for key, value in expected.items():
        # Older manifests also stored the family inside parameters.
        actual = manifest.get(key)
        if key == "parameters" and isinstance(actual, dict):
            actual = {k: v for k, v in actual.items() if k != "index_type"}
        if actual != value:
            raise ValueError(f"FAISS index does not match manifest field {key}")
    return index, manifest
