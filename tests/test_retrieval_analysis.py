import numpy as np
import pandas as pd
import pytest

from src.audio_classification import retrieval_analysis as analysis
from src.audio_classification.search import genre_retrieval_metrics


def test_artist_bootstrap_keeps_tracks_together_and_preserves_pairing():
    # Artist 7 contributes three tracks and artist 9 contributes one.
    scores = pd.DataFrame(
        {"exact": [0.0, 0.0, 1.0, 1.0], "hnsw": [0.1, 0.1, 1.0, 1.0]},
        index=[1, 2, 3, 4],
    )
    scores["delta"] = scores.hnsw - scores.exact
    artists = pd.Series({4: 9, 3: 7, 2: 7, 1: 7})
    result = analysis.artist_bootstrap(scores, artists, draws=1000)
    assert result.loc["exact", "mean"] == pytest.approx(0.5)
    assert result.loc["exact", "lower_95"] == pytest.approx(1 / 3)
    assert result.loc["delta", "mean"] == pytest.approx(0.05)
    assert result.loc["delta", "lower_95"] == 0
    assert result.loc["delta", "upper_95"] == pytest.approx(0.2 / 3)
    reordered = analysis.artist_bootstrap(scores.iloc[::-1], artists, draws=1000)
    pd.testing.assert_frame_equal(result, reordered)


def test_artist_bootstrap_rejects_unpaired_or_unmapped_queries():
    scores = pd.DataFrame({"delta": [0.1, 0.2]}, index=[1, 2])
    with pytest.raises(ValueError, match="artist and complete"):
        analysis.artist_bootstrap(scores, pd.Series({1: 7}))
    with pytest.raises(ValueError, match="two artists"):
        analysis.artist_bootstrap(scores, pd.Series({1: 7, 2: 7}))
    with pytest.raises(ValueError, match="artist and complete"):
        analysis.artist_bootstrap(scores.assign(delta=np.nan), pd.Series({1: 7, 2: 9}))


def test_genre_matrix_and_reports_count_missing_neighbors_as_misses():
    ids = np.array([[10, -1], [20, 10], [20, 30]])
    args = (
        np.array([0, 0, 1]),
        np.array([10, 20, 30]),
        np.array([0, 1, 0]),
        np.array(["Jazz", "Rock"]),
    )
    shares = analysis.neighbor_genre_shares(ids, *args)
    np.testing.assert_allclose(shares.to_numpy(), [[0.5, 0.25], [0.5, 0.5]])
    rows = genre_retrieval_metrics(ids, *args, (1, 2))
    queries, genres = analysis.relevance_tables(
        {"flat_exact": {"per_query": rows}}, np.array([102, 305, 781])
    )
    assert queries.query_track_id.tolist() == [102, 102, 305, 305, 781, 781]
    jazz = genres[(genres.genre == "Jazz") & (genres.k == 2)].iloc[0]
    assert jazz.queries == 2
    assert jazz.precision_at_k == shares.loc["Jazz", "Jazz"]
    assert jazz.map_at_k == pytest.approx((0.5 + 0.25) / 2)


def test_listening_catalog_is_optional_and_excludes_test_tracks(tmp_path):
    data = {
        "track_ids": np.array([1, 2, 3]),
        "artist_ids": np.array([101, 102, 103]),
        "genres": np.array(["Jazz", "Rock"]),
        "labels": np.array([0, 1, 0]),
        "splits": np.array(["training", "validation", "test"]),
    }
    path = tmp_path / "tracks.csv"
    catalog = analysis.listening_catalog(data, path)
    assert catalog.index.tolist() == [1, 2]
    assert catalog.loc[2, "genre"] == "Rock"
    path.write_text(
        ",artist,track,track\n,name,genre_top,title\ntrack_id,,,\n"
        "3,Test artist,Jazz,Hidden\n2,Demo artist,Rock,Example\n",
        encoding="utf-8",
    )
    named = analysis.listening_catalog(data, path)
    assert named.index.tolist() == [1, 2]
    assert named.loc[2, "artist"] == "Demo artist"
    assert named.loc[2, "title"] == "Example"
