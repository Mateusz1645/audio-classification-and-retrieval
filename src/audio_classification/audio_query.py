"""Audio file queries against a training-only FAISS gallery."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np
import torch

from .features import MelSpectrogramExtractor
from .models import AudioCNN, AudioResNet18
from .search import search_faiss_index


class InvalidAudio(ValueError):
    """Audio that cannot supply a valid query under the training protocol."""


@dataclass
class AudioResult:
    embedding: np.ndarray
    track_ids: np.ndarray
    scores: np.ndarray
    segments: int
    timings_ms: dict[str, float]


class AudioSearch:
    """Reuse a loaded FP32 encoder and FAISS index across independent queries."""

    def __init__(
        self,
        model: torch.nn.Module,
        extractor: MelSpectrogramExtractor,
        index: faiss.Index,
        device: str | torch.device = "cpu",
    ):
        self.device = torch.device(device)
        self.model = model.to(device=self.device, dtype=torch.float32).eval()
        self.extractor = extractor
        self.index = index

    @classmethod
    def from_checkpoint(
        cls, path: Path, genres: np.ndarray, index: faiss.Index, device: str = "cpu"
    ) -> "AudioSearch":
        """Restore notebook 03 weights without downloading pretrained parameters."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not np.array_equal(checkpoint["genres"], genres):
            raise ValueError("Checkpoint genres differ from the embedding export")
        params = checkpoint["parameters"]
        if params["embedding_dim"] != index.d:
            raise ValueError("Checkpoint and index embedding dimensions differ")
        config = checkpoint["model_config"]
        if params["model"] == "AudioResNet18":
            model = AudioResNet18(**{**config, "pretrained": False})
        elif params["model"] == "AudioCNN":
            model = AudioCNN(**config)
        else:
            raise ValueError(f"Unknown audio model: {params['model']}")
        model.load_state_dict(checkpoint["model_state_dict"])
        keys = ("sample_rate", "n_fft", "hop_length", "n_mels", "segment_duration")
        extractor = MelSpectrogramExtractor(**{key: params[key] for key in keys})
        return cls(model, extractor, index, device)

    def search_file(self, path: str | Path, k: int) -> AudioResult:
        """Time the complete file-to-neighbor path with the model already loaded."""
        start = perf_counter()
        waveform = self.extractor.load_waveform(str(path))
        decoded = perf_counter()
        result = self.search_waveform(waveform, k)
        result.timings_ms["total"] = (perf_counter() - start) * 1000
        result.timings_ms["decode_resample"] = (decoded - start) * 1000
        return result

    @torch.inference_mode()
    def search_waveform(self, waveform: torch.Tensor, k: int) -> AudioResult:
        """Search a mono waveform at the extractor's sample rate, without padding."""
        start = perf_counter()
        length = self.extractor.segment_samples
        segments = waveform.shape[-1] // length
        if not segments:
            raise InvalidAudio("Clip contains no complete segment")
        waveform = waveform[..., : segments * length]
        if not torch.isfinite(waveform).all():
            raise InvalidAudio("Non-finite audio samples")
        if not waveform.any():
            raise InvalidAudio("Silent audio")
        specs = self.extractor.transform_waveform(waveform)
        if not torch.isfinite(specs).all():
            raise InvalidAudio("Non-finite spectrogram")
        prepared = perf_counter()

        # Bound encoder memory for long files. Match notebook 03 by averaging
        # segment features before normalization. CPU transfer waits for CUDA.
        with torch.autocast(self.device.type, enabled=False):
            parts = [
                self.model.extract_embeddings(batch.to(self.device)).float().cpu()
                for batch in specs.split(32)
            ]
        vector = torch.cat(parts).mean(dim=0)
        norm = vector.norm()
        if not torch.isfinite(norm) or norm <= 1e-12:
            raise ValueError("Encoder produced an invalid track embedding")
        embedding = (vector / norm).numpy()
        encoded = perf_counter()
        ids, scores = search_faiss_index(self.index, embedding[None, :], k)
        searched = perf_counter()
        return AudioResult(
            embedding=embedding,
            track_ids=ids[0],
            scores=scores[0],
            segments=segments,
            timings_ms={
                "log_mel": (prepared - start) * 1000,
                "embedding": (encoded - prepared) * 1000,
                "search": (searched - encoded) * 1000,
            },
        )
