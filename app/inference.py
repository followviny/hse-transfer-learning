"""CPU inference with the architecture and preprocessing from scripts/ml_core.py."""
from io import BytesIO
from threading import Lock
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

from app.config import WEIGHTS
from app.database import Prediction

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000


class InvalidImage(ValueError):
    pass


def preprocess(data: bytes) -> torch.Tensor:
    try:
        with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as source:
            if source.width * source.height > MAX_PIXELS or getattr(source, "is_animated", False):
                raise InvalidImage
            image = ImageOps.exif_transpose(source).convert("RGB")
            image = ImageOps.contain(image, (128, 128), method=Image.Resampling.BILINEAR)
    except (OSError, ValueError, SyntaxError, ZeroDivisionError, Image.DecompressionBombError) as exc:
        raise InvalidImage from exc
    canvas = Image.new("RGB", (128, 128), (127, 127, 127))
    canvas.paste(image, ((128 - image.width) // 2, (128 - image.height) // 2))
    rgb = torch.from_numpy(np.array(canvas))
    batch = rgb.permute(2, 0, 1).unsqueeze(0).float() / 255
    return (batch - 0.5) / 0.5


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        layers = []
        for cin, cout, stride in [(3, 16, 2), (16, 32, 1), (32, 64, 1)]:
            layers.extend([
                nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2),
            ])
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Conv2d(64, num_classes, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten()
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class Classifier:
    def __init__(self):
        checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        self.version = checkpoint["run_id"]
        self.classes = checkpoint["classes"]
        self.model = SmallCNN(len(self.classes))
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        # Limit the number of large decoded images in memory at once.
        self.lock = Lock()

    @torch.inference_mode()
    def predict(self, data: bytes) -> Prediction:
        with self.lock:
            start = perf_counter()
            scores = self.model(preprocess(data)).softmax(dim=1)[0]
            confidence, index = scores.max(dim=0)
            elapsed = (perf_counter() - start) * 1000
        plant, condition = self.classes[index.item()].split("___", 1)
        return Prediction(
            plant=plant.replace("_", " ").strip(),
            condition=condition.replace("_", " ").strip(),
            confidence=round(confidence.item(), 6),
            model_version=self.version,
            inference_ms=round(elapsed, 3),
        )
