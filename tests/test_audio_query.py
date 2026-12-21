import numpy as np
import pytest
import soundfile as sf
import torch

from src.audio_classification import robustness, search
from src.audio_classification.audio_query import AudioSearch, InvalidAudio
from src.audio_classification.features import MelSpectrogramExtractor


class SegmentEncoder(torch.nn.Module):
    def extract_embeddings(self, specs):
        return torch.tensor([[3.0, 0.0], [0.0, 4.0]])[: len(specs)]


@pytest.fixture
def engine():
    index = search.build_faiss_index(np.eye(2), [20, 30], "flat")
    extractor = MelSpectrogramExtractor(
        sample_rate=8000, n_fft=256, hop_length=64, n_mels=16
    )
    return AudioSearch(SegmentEncoder(), extractor, index)


def write_tone(path):
    # Two full segments plus an unused tail, with stereo downmix and resampling.
    samples = np.arange(16000 * 7) / 16000
    tone = 0.1 * np.sin(2 * np.pi * 440 * samples)
    sf.write(path, np.stack([tone, tone / 2], axis=1), 16000)


def test_audio_file_uses_training_preprocessing_and_pools_before_normalization(
    tmp_path, engine
):
    path = tmp_path / "tone.wav"
    write_tone(path)
    waveform = engine.extractor.load_waveform(str(path))
    assert waveform.shape == (1, 56000)
    torch.testing.assert_close(
        engine.extractor.transform_waveform(waveform),
        engine.extractor.process_file(str(path)),
    )
    result = engine.search_file(path, 2)
    assert result.segments == 2
    np.testing.assert_allclose(result.embedding, [0.6, 0.8], atol=1e-6)
    np.testing.assert_array_equal(result.track_ids, [30, 20])
    assert not engine.model.training
    assert result.timings_ms["total"] >= result.timings_ms["embedding"] >= 0


@pytest.mark.parametrize(
    ("waveform", "message"),
    [
        (torch.ones(1, 7999), "complete segment"),
        (torch.zeros(1, 24000), "Silent"),
        (torch.full((1, 24000), torch.nan), "Non-finite"),
    ],
)
def test_bad_audio_is_not_searched(engine, waveform, message):
    with pytest.raises(InvalidAudio, match=message):
        engine.search_waveform(waveform, 1)


def test_controlled_variants_have_requested_lengths_and_snr():
    wave = torch.sin(torch.arange(6 * 8000).float())[None, :]
    variants = dict(robustness.audio_variants(wave, 8000, 42))
    for seconds in (1, 3, 6):
        assert variants[f"First {seconds} s"].shape[-1] == seconds * 8000
    for db in (20, 10, 0):
        noise = variants[f"Noise {db} dB"] - wave
        measured = 20 * torch.log10(wave.norm() / noise.norm())
        assert measured.item() == pytest.approx(db, abs=1e-4)
    again = dict(robustness.audio_variants(wave, 8000, 42))
    torch.testing.assert_close(variants["Noise 10 dB"], again["Noise 10 dB"])


def test_validation_only_paired_metrics_and_timings(engine, tmp_path):
    data = {
        "track_ids": np.array([20, 30, 40, 50]),
        "artist_ids": np.array([2, 3, 4, 5]),
        "genres": np.array(["Rock"]),
        "labels": np.zeros(4, dtype=int),
        "splits": np.array(["training", "training", "validation", "test"]),
        "embeddings": np.tile([0.6, 0.8], (4, 1)),
    }
    # Only the validation file exists. Any attempt to read another split fails.
    path = tmp_path / "tone.wav"
    write_tone(path)
    (tmp_path / "000").mkdir()
    path.rename(tmp_path / "000" / "000040.mp3")
    rows, timings = robustness.evaluate_audio_queries(
        engine, data, tmp_path, k=2, per_genre=1, warmup=1, repeats=2
    )
    summary = robustness.summarize_conditions(rows)
    assert rows.track_id.unique().tolist() == [40]
    assert len(rows) == 8
    assert summary.loc["First 1 s", "accepted"] == 0
    assert np.isnan(summary.loc["First 1 s", "precision_at_k"])
    assert summary.loc["Clean", "precision_at_k"] == 1
    assert summary.loc["Clean", "clean_overlap_at_k"] == 1
    assert summary.loc["First 3 s", "precision_delta"] == 0
    assert len(timings) == 2
    latency = robustness.summarize_latency(timings)
    assert latency.loc["total", "p50_ms"] == pytest.approx(timings.total.median())

    data["embeddings"][2] = [1, 0]
    with pytest.raises(ValueError, match="export cosine"):
        robustness.evaluate_audio_queries(
            engine, data, tmp_path, k=2, per_genre=1, warmup=0
        )


def test_unlabeled_external_probes_report_invalid_files(tmp_path, engine):
    write_tone(tmp_path / "audio.wav")
    (tmp_path / "broken.wav").write_bytes(b"invalid")
    probes = robustness.evaluate_domain_probes(
        engine, tmp_path, {20: "Jazz", 30: "Rock"}, k=2
    )
    assert set(probes.source) == {"synthetic", "external"}
    assert "precision_at_k" not in probes
    assert len(probes[probes["query"] == "audio.wav"]) == 2
    assert probes[probes["query"] == "broken.wav"].iloc[0].status != "ok"
