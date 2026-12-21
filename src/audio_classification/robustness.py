"""Paired validation stress tests and unlabeled probes for audio retrieval."""

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torchaudio.functional import resample

from .audio_query import AudioResult, AudioSearch, InvalidAudio
from .data import get_audio_path
from .search import genre_retrieval_metrics


def validation_sample(
    data: dict[str, np.ndarray], per_genre: int, seed: int
) -> np.ndarray:
    """Sample validation row positions equally by genre without replacement."""
    if per_genre < 1:
        raise ValueError("per_genre must be positive")
    rng = np.random.default_rng(seed)
    positions = []
    for label, genre in enumerate(data["genres"]):
        candidates = np.flatnonzero(
            (data["splits"] == "validation") & (data["labels"] == label)
        )
        if candidates.size < per_genre:
            raise ValueError(f"Too few validation tracks for {genre}")
        positions.extend(rng.choice(candidates, size=per_genre, replace=False))
    return rng.permutation(positions)


def audio_variants(waveform: torch.Tensor, sample_rate: int, seed: int):
    """Yield controlled changes to the same resampled mono validation signal."""
    for seconds in (1, 3, 6):
        end = seconds * sample_rate
        yield (
            f"First {seconds} s",
            waveform[:, :end] if end <= waveform.size(1) else None,
        )

    # Reuse one noise realization per track. Scale in floating point without
    # clipping so that the requested signal-to-noise ratios are preserved.
    noise = torch.randn(waveform.shape, generator=torch.Generator().manual_seed(seed))
    noise *= waveform.norm() / noise.norm()
    for snr in (20, 10, 0):
        yield f"Noise {snr} dB", waveform + noise * 10 ** (-snr / 20)

    narrow = resample(waveform, sample_rate, 8000)
    yield "8 kHz channel", resample(narrow, 8000, sample_rate)[:, : waveform.size(1)]


def _match_metrics(
    result: AudioResult,
    reference: AudioResult,
    label: int,
    gallery_ids: np.ndarray,
    gallery_labels: np.ndarray,
    genres: np.ndarray,
) -> dict:
    k = len(result.track_ids)
    scores = genre_retrieval_metrics(
        result.track_ids[None, :],
        np.array([label]),
        gallery_ids,
        gallery_labels,
        genres,
        (k,),
    )[0]
    scores.pop("query_position")
    shared = (set(result.track_ids) & set(reference.track_ids)) - {-1}
    return {
        **scores,
        "segments": result.segments,
        "clean_cosine": float(np.clip(reference.embedding @ result.embedding, -1, 1)),
        "clean_overlap_at_k": len(shared) / k,
        "top_track_id": int(result.track_ids[0]) if result.track_ids[0] != -1 else None,
    }


def evaluate_audio_queries(
    engine: AudioSearch,
    data: dict[str, np.ndarray],
    audio_dir: Path,
    *,
    k: int,
    per_genre: int = 4,
    seed: int = 42,
    repeats: int = 3,
    warmup: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time clean files only and compare each perturbation to its clean query.

    Each clean query contributes once to relevance even when timed repeatedly.
    Decode errors are recorded. Invalid embeddings and index mismatches are fatal.
    """
    if repeats < 1 or warmup < 0:
        raise ValueError("Use positive repeats and non-negative warmup")
    positions = validation_sample(data, per_genre, seed)
    gallery = data["splits"] == "training"
    gallery_ids = data["track_ids"][gallery]
    gallery_labels = data["labels"][gallery]
    genres = data["genres"]
    rows, timings = [], []
    for pos in positions:
        track_id = int(data["track_ids"][pos])
        label = int(data["labels"][pos])
        path = get_audio_path(str(audio_dir), track_id)
        query = {
            "track_id": track_id,
            "artist_id": int(data["artist_ids"][pos]),
            "genre": str(genres[label]),
        }
        try:
            if not timings:
                for _ in range(warmup):
                    engine.search_file(path, k)
            clean = engine.search_file(path, k)
        except (InvalidAudio, sf.LibsndfileError) as exc:
            rows.append({**query, "condition": "Clean", "status": str(exc)})
            continue
        similarity = float(np.clip(data["embeddings"][pos] @ clean.embedding, -1, 1))
        if not np.isfinite(similarity) or similarity < 0.999:
            raise ValueError(
                f"Track {track_id} has export cosine {similarity:.6f}. "
                "Check the checkpoint, source audio and preprocessing settings."
            )
        timings.append({"track_id": track_id, "repeat": 1, **clean.timings_ms})
        for repeat in range(2, repeats + 1):
            timed = engine.search_file(path, k)
            timings.append({"track_id": track_id, "repeat": repeat, **timed.timings_ms})

        args = (clean, label, gallery_ids, gallery_labels, genres)
        baseline = _match_metrics(clean, *args)
        rows.append(
            {
                **query,
                "condition": "Clean",
                "status": "ok",
                **baseline,
                "export_cosine": similarity,
                "precision_delta": 0.0,
            }
        )
        waveform = engine.extractor.load_waveform(path)
        for condition, variant in audio_variants(
            waveform, engine.extractor.sample_rate, seed + track_id
        ):
            row = {**query, "condition": condition}
            if variant is None:
                rows.append({**row, "status": "Source shorter than requested clip"})
                continue
            try:
                result = engine.search_waveform(variant, k)
            except InvalidAudio as exc:
                rows.append({**row, "status": str(exc)})
                continue
            metrics = _match_metrics(result, *args)
            rows.append(
                {
                    **row,
                    "status": "ok",
                    **metrics,
                    "precision_delta": metrics["precision_at_k"]
                    - baseline["precision_at_k"],
                }
            )
    if not timings:
        raise ValueError(
            f"No usable validation audio. First failure: {rows[0]['status']}"
        )
    return pd.DataFrame(rows), pd.DataFrame(timings)


def summarize_conditions(rows: pd.DataFrame) -> pd.DataFrame:
    """Average accepted queries while retaining denominators for rejected clips."""
    return rows.groupby("condition", sort=False).agg(
        attempted=("track_id", "size"),
        accepted=("precision_at_k", "count"),
        precision_at_k=("precision_at_k", "mean"),
        precision_delta=("precision_delta", "mean"),
        recall_at_k=("recall_at_k", "mean"),
        map_at_k=("ap_at_k", "mean"),
        ndcg_at_k=("ndcg_at_k", "mean"),
        clean_overlap_at_k=("clean_overlap_at_k", "mean"),
        clean_cosine=("clean_cosine", "mean"),
    )


def summarize_latency(timings: pd.DataFrame) -> pd.DataFrame:
    """Compute quantiles from complete requests, including the measured total."""
    stages = ["decode_resample", "log_mel", "embedding", "search", "total"]
    return (
        timings[stages]
        .quantile([0.5, 0.95])
        .T.rename(columns={0.5: "p50_ms", 0.95: "p95_ms"})
    )


def evaluate_domain_probes(
    engine: AudioSearch,
    external_dir: Path,
    gallery_genres: dict[int, str],
    *,
    k: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Inspect unlabeled non-music signals and optional local out-of-domain files.

    Keep synthetic and external sources distinct. No genre relevance is assumed.
    """
    sr = engine.extractor.sample_rate
    time = torch.arange(2 * engine.extractor.segment_samples) / sr
    beeps = 0.3 * torch.sin(2 * torch.pi * 880 * time) * (time % 1 < 0.3)
    noise = 0.1 * torch.randn(time.shape, generator=torch.Generator().manual_seed(seed))
    rows = []

    def record(source, name, result):
        for rank, (track, score) in enumerate(
            zip(result.track_ids, result.scores), start=1
        ):
            rows.append(
                {
                    "source": source,
                    "query": name,
                    "status": "ok" if track != -1 else "Missing neighbor",
                    "rank": rank,
                    "neighbor_track_id": int(track) if track != -1 else None,
                    "neighbor_genre": gallery_genres[int(track)]
                    if track != -1
                    else None,
                    "cosine_similarity": float(score) if track != -1 else None,
                }
            )

    for name, waveform in (("Pulsed tone", beeps), ("White noise", noise)):
        record("synthetic", name, engine.search_waveform(waveform[None, :], k))
    if external_dir.is_dir():
        extensions = {".mp3", ".wav", ".flac", ".ogg"}
        for path in sorted(external_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in extensions:
                continue
            try:
                result = engine.search_file(path, k)
            except (InvalidAudio, sf.LibsndfileError) as exc:
                rows.append(
                    {"source": "external", "query": path.name, "status": str(exc)}
                )
            else:
                record("external", path.name, result)
    return pd.DataFrame(rows)
