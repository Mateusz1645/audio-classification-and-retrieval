import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class AudioCNN(nn.Module):
    """Classify log-Mel segments with a four-block convolutional network.

    Inputs have shape [segments, 1, mel_bins, time_frames]. The embedding
    layer also exposes features for track-level similarity search.
    """

    def __init__(self, num_classes: int = 8, embedding_dim: int = 512):
        super().__init__()
        layers = []
        in_channels = 1
        for out_channels in (32, 64, 128, 256):
            layers.extend(
                [
                    nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
            in_channels = out_channels

        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.embedding = nn.Linear(256, embedding_dim)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def extract_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize each segment and return [segments, embedding_dim] features."""
        mean = x.mean(dim=(-2, -1), keepdim=True)
        # Keep silent or constant segments finite during normalization.
        std = x.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp_min(1e-6)
        x = self.features((x - mean) / std)
        return self.embedding(self.pool(x).flatten(1)).relu()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return unnormalized class scores for each input segment."""
        return self.classifier(self.dropout(self.extract_embeddings(x)))


class AudioResNet18(nn.Module):
    """Fine-tuned ResNet-18 for 1-channel log-Mel spectrogram segments.

    Each segment is normalized independently, replicated across 3 channels to
    preserve pretrained ImageNet conv1 filters, and passed through ResNet-18
    to produce a 512-dimensional embedding before the linear classifier.
    """

    def __init__(
        self,
        num_classes: int = 8,
        pretrained: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.embedding_dim = in_features
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(in_features, num_classes)

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize each segment and return [segments, 512] features."""
        mean = x.mean(dim=(-2, -1), keepdim=True)
        std = x.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp_min(1e-6)
        x_norm = (x - mean) / std
        if x_norm.shape[1] == 1:
            x_norm = x_norm.repeat(1, 3, 1, 1)
        return self.backbone(x_norm)

    def extract_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for extract_embedding to match AudioCNN and evaluate_model."""
        return self.extract_embedding(x)

    def forward(
        self, x: torch.Tensor, return_embedding: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return class logits (and optionally 512-D embeddings) per segment."""
        embeddings = self.extract_embedding(x)
        logits = self.classifier(self.dropout(embeddings))
        if return_embedding:
            return logits, embeddings
        return logits
