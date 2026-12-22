"""Reporting and listening examples for the FAISS retrieval notebook."""

import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.ticker import LogLocator

INDEX_LABELS = {"flat_exact": "Exact", "hnsw_tuned": "Tuned HNSW", "random": "Random"}


def artist_bootstrap(
    scores: pd.DataFrame,
    artist_by_track: pd.Series,
    *,
    draws: int = 10_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Track-weighted means and 95% percentile intervals, resampling artists.

    Supply one row per query track. Compute paired differences on that row
    before calling. Every draw retains all tracks of each sampled artist.
    """
    if draws < 1 or scores.empty or not scores.index.is_unique:
        raise ValueError("Provide unique query tracks and a positive draw count")
    artists = artist_by_track.reindex(scores.index)
    if artists.isna().any() or not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Every query needs an artist and complete finite scores")
    grouped = scores.groupby(artists, sort=True)
    counts = grouped.size().to_numpy()
    sums = grouped.sum().to_numpy()
    if len(counts) < 2:
        raise ValueError("At least two artists are required")

    rng = np.random.default_rng(seed)
    means = np.empty((draws, scores.shape[1]))
    for start in range(0, draws, 256):
        batch = means[start : start + 256]
        sample = rng.integers(len(counts), size=(len(batch), len(counts)))
        batch[:] = sums[sample].sum(axis=1) / counts[sample].sum(axis=1, keepdims=True)
    lower, upper = np.quantile(means, [0.025, 0.975], axis=0)
    return pd.DataFrame(
        {
            "tracks": len(scores),
            "artists": len(counts),
            "mean": scores.mean(),
            "lower_95": lower,
            "upper_95": upper,
        },
        index=scores.columns,
    )


def relevance_tables(
    results: dict[str, dict[str, Any]], query_track_ids: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return scores keyed by query track and averages within each genre."""
    queries = pd.concat(
        [
            pd.DataFrame(result["per_query"]).assign(index=name)
            for name, result in results.items()
        ],
        ignore_index=True,
    )
    queries.insert(0, "query_track_id", query_track_ids[queries.pop("query_position")])
    by_genre = queries.groupby(["index", "genre", "k"], as_index=False).agg(
        queries=("query_track_id", "size"),
        precision_at_k=("precision_at_k", "mean"),
        recall_at_k=("recall_at_k", "mean"),
        map_at_k=("ap_at_k", "mean"),
        ndcg_at_k=("ndcg_at_k", "mean"),
    )
    return queries, by_genre


def neighbor_genre_shares(
    neighbor_ids: np.ndarray,
    query_labels: np.ndarray,
    gallery_track_ids: np.ndarray,
    gallery_labels: np.ndarray,
    genre_names: np.ndarray,
) -> pd.DataFrame:
    """Return shares of all requested ranks. Missing slots reduce row totals."""
    lookup = pd.Series(gallery_labels, index=gallery_track_ids)
    flat_ids = neighbor_ids.ravel()
    valid = flat_ids != -1
    labels = lookup.loc[flat_ids[valid]].to_numpy()
    k = neighbor_ids.shape[1]
    counts = np.zeros((len(genre_names), len(genre_names)), dtype=int)
    np.add.at(counts, (np.repeat(query_labels, k)[valid], labels), 1)
    totals = np.bincount(query_labels, minlength=len(genre_names)) * k
    return pd.DataFrame(counts, index=genre_names, columns=genre_names).div(
        np.where(totals, totals, np.nan), axis=0
    )


def plot_index_tradeoffs(
    metrics: pd.DataFrame, selected: dict[str, Any], recall_target: float
) -> Figure:
    """Compare efSearch settings at one k and show each graph's build cost once."""
    k = selected["k"]
    subset = metrics.loc[metrics["k"] == k]
    fig, (speed, cost) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    colors = iter(
        sns.color_palette("colorblind", n_colors=len(subset["index"].unique()))
    )
    for name, group in subset.groupby("index", sort=False):
        group = group.sort_values("ef_search")
        first = group.iloc[0]
        color = next(colors)
        flat = name == "flat_exact"
        label = (
            "Exact"
            if flat
            else f"M={int(first.hnsw_m)}, efC={int(first.ef_construction)}"
        )
        marker = "D" if flat else "o"
        speed.plot(
            group.search_p50_ms,
            group.ann_recall_at_k * 100,
            marker=marker,
            ms=5,
            lw=1.5,
            color=color,
            label=label,
        )
        cost.scatter(
            first.index_bytes / 2**20,
            first.build_seconds,
            marker=marker,
            s=90,
            color=color,
            edgecolors="white",
        )
    speed.axhline(100 * recall_target, color="0.4", ls="--", label="Recall target")
    speed.scatter(
        selected["search_p50_ms"],
        100 * selected["ann_recall_at_k"],
        marker="*",
        s=225,
        edgecolors="black",
        color="#ffd166",
        zorder=5,
        label="Selected",
    )
    speed.set(
        xscale="log",
        xlabel="Median search time (ms, log scale)",
        ylabel=f"ANN recall@{k} (%)",
        title="Validation speed and fidelity",
    )
    speed.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    speed.xaxis.set_major_formatter("{x:g}")
    speed.xaxis.set_minor_formatter("")
    cost.set(
        xlabel="Serialized size (MiB)",
        ylabel="Build time (seconds)",
        title="Construction cost per index",
    )
    for axis in (speed, cost):
        axis.grid(alpha=0.2)
        axis.set_axisbelow(True)
    handles, labels = speed.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False)
    return fig


def plot_relevance(
    summary: pd.DataFrame,
    by_genre: pd.DataFrame,
    selected_name: str,
    k: int,
) -> Figure:
    """Compare precision by cutoff and by query genre."""
    fig, (overall, genres) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    colors = {"flat_exact": "#0072B2", "hnsw_tuned": "#D55E00", "random": "#67737f"}
    for name, group in summary.groupby("index", sort=False):
        group = group.sort_values("k")
        overall.plot(
            group.k,
            group.precision_at_k * 100,
            marker="o",
            label=INDEX_LABELS[name],
            markersize=10 if name == "flat_exact" else 5,
            markerfacecolor="none" if name == "flat_exact" else colors[name],
            color=colors[name],
            ls="--" if name != "flat_exact" else "-",
        )
    overall.set(
        xticks=sorted(summary.k.unique()),
        xlabel="k",
        ylabel="Precision (%)",
        title="Genre matches by cutoff",
        ylim=(0, 100),
    )
    overall.legend(frameon=False)
    precision = by_genre.loc[by_genre.k == k].pivot(
        index="genre", columns="index", values="precision_at_k"
    )
    order = ["random", selected_name]
    (100 * precision[order]).rename(columns=INDEX_LABELS).plot.barh(
        ax=genres, color=[colors[n] for n in order]
    )
    genres.set(
        title=f"Precision@{k} by query genre",
        xlabel="Precision (%)",
        ylabel="",
        xlim=(0, 100),
    )
    genres.legend(frameon=False, loc="lower right")
    for axis in (overall, genres):
        axis.grid(alpha=0.2)
        axis.set_axisbelow(True)
    return fig


def plot_neighbor_genres(shares: pd.DataFrame, selected_name: str, k: int) -> Figure:
    """Display within-genre precision on the diagonal and confusions off it."""
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    sns.heatmap(
        shares,
        ax=ax,
        annot=True,
        fmt=".1%",
        cmap="Blues",
        vmin=0,
        vmax=1,
        linewidths=0.4,
        cbar=False,
    )
    ax.set(
        title=f"{INDEX_LABELS[selected_name]} · top {k} neighbors by query genre",
        xlabel="Retrieved genre",
        ylabel="Query genre",
    )
    ax.tick_params(axis="x", labelrotation=35)
    ax.tick_params(axis="y", labelrotation=0)
    return fig


def plot_audio_robustness(
    conditions: pd.DataFrame, latency: pd.DataFrame, k: int
) -> Figure:
    """Compare accepted audio queries and measured file-to-search latency."""
    fig, (quality, timing) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    accepted = conditions.loc[conditions["accepted"] > 0]
    scores = accepted[["precision_at_k", "clean_overlap_at_k"]] * 100
    scores.columns = [f"Precision@{k}", f"Overlap with clean top {k}"]
    scores.plot.barh(ax=quality, color=["#126987", "#E59738"], width=0.76)
    quality.invert_yaxis()
    quality.set(
        title="Validation queries with complete audio segments",
        ylabel="",
        xlabel="Share of returned neighbors (%)",
        xlim=(0, 100),
    )
    stages = latency.rename(
        index={
            "decode_resample": "Decode and resample",
            "log_mel": "Log-Mel",
            "embedding": "Embedding",
            "search": "Vector search",
            "total": "End to end",
        }
    )
    for column, color, marker in (
        ("p50_ms", "#126987", "o"),
        ("p95_ms", "#E59738", "D"),
    ):
        timing.scatter(
            stages[column],
            stages.index,
            label=column[:3],
            marker=marker,
            color=color,
            s=55,
        )
    timing.invert_yaxis()
    timing.set(
        title="Clean file latency", xscale="log", xlabel="Milliseconds (log scale)"
    )
    for ax in (quality, timing):
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=2, frameon=False
        )
    return fig


def listening_catalog(data: dict[str, np.ndarray], tracks_csv: Path) -> pd.DataFrame:
    """Attach optional FMA artist names and titles to training and validation IDs."""
    available = data["splits"] != "test"
    catalog = pd.DataFrame(
        {
            "track_id": data["track_ids"][available],
            "split": data["splits"][available],
            "artist_id": data["artist_ids"][available],
            "genre": data["genres"][data["labels"][available]],
        }
    ).set_index("track_id")
    if tracks_csv.is_file():
        # Read only the three required columns from the multi-level FMA CSV.
        with tracks_csv.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            columns = list(zip(next(reader), next(reader), strict=True))
        use = {
            0: "track_id",
            columns.index(("artist", "name")): "artist",
            columns.index(("track", "title")): "title",
        }
        names = pd.read_csv(tracks_csv, header=None, skiprows=3, usecols=list(use))
        catalog = catalog.join(names.rename(columns=use).set_index("track_id"))
    return catalog
