"""Skin-lesion inference with the trained EfficientNet-B0 checkpoint.

The preprocessing (`preprocessing.transforms.get_eval_transform`) and the architecture
(`training.model.build_model`) are imported from the ml/ folder, so inference uses exactly the code
used for training and evaluation. The model is loaded from disk only; nothing is trained here, and
if no valid checkpoint exists the service raises ModelUnavailableError instead of guessing.
"""

from __future__ import annotations

import io
import json
import logging
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from app.config import settings

logger = logging.getLogger(__name__)

CHECKPOINT_NAME = "best_model.pt"
MAPPING_NAME = "class_mapping.json"
EXPECTED_ARCH = "efficientnet_b0"


class ModelUnavailableError(Exception):
    """No usable trained model. Details are for logs; `public_message` is safe to show to clients."""

    public_message = "The skin screening model is not available on this server."


class PredictionError(Exception):
    """Inference failed on a valid image."""


@dataclass(frozen=True)
class Prediction:
    scores: dict[str, float]  # class code -> softmax score, in model class order
    top: list[tuple[str, float]]  # sorted descending
    labels: dict[str, str]
    architecture: str
    trained_epoch: int | None
    classes: list[str]


class SkinPredictor:
    def __init__(self, model_dir: Path, ml_dir: Path):
        self.model_dir = Path(model_dir)
        self.ml_dir = Path(ml_dir)
        self._lock = threading.Lock()
        self._model = None
        self._transform = None
        self._device = None
        self._classes: list[str] = []
        self._labels: dict[str, str] = {}
        self._epoch: int | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def ensure_loaded(self) -> None:
        """Load the model once (thread-safe). Raises ModelUnavailableError if it cannot be loaded."""
        if self._model is not None:
            return
        with self._lock:
            if self._model is None:
                self._load()

    # ------------------------------------------------------------------ loading
    def _load(self) -> None:
        ckpt_path = self.model_dir / CHECKPOINT_NAME
        mapping_path = self.model_dir / MAPPING_NAME
        if not ckpt_path.is_file():
            logger.warning("Skin model checkpoint not found at %s", ckpt_path)
            raise ModelUnavailableError(f"checkpoint not found: {ckpt_path}")
        if not mapping_path.is_file():
            logger.warning("Class mapping not found at %s", mapping_path)
            raise ModelUnavailableError(f"class mapping not found: {mapping_path}")

        try:
            if str(self.ml_dir) not in sys.path:
                sys.path.append(str(self.ml_dir))
            import torch
            from preprocessing.transforms import get_eval_transform
            from training.model import build_model
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not import ML code from %s", self.ml_dir)
            raise ModelUnavailableError("ML code or PyTorch is not importable") from exc

        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
            mapping = json.loads(mapping_path.read_text(encoding="utf-8"))

            classes = list(ckpt["classes"])
            if classes != mapping["classes"]:
                raise ValueError(f"classes in checkpoint {classes} differ from {MAPPING_NAME} {mapping['classes']}")
            if ckpt.get("arch") != EXPECTED_ARCH:
                raise ValueError(f"unexpected architecture {ckpt.get('arch')!r}")
            if (ckpt.get("config") or {}).get("limit_samples"):
                raise ValueError("checkpoint comes from a development run on a data subset (limit_samples)")

            image_size = int(ckpt["image_size"])
            model = build_model(len(classes), pretrained=False)  # weights come from the checkpoint, no download
            model.load_state_dict(ckpt["model_state"])
            model.to(device).eval()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to load skin model from %s", ckpt_path)
            raise ModelUnavailableError(f"invalid checkpoint: {exc}") from exc

        self._device = device
        self._transform = get_eval_transform(image_size)
        self._classes = classes
        self._labels = dict(mapping.get("descriptions", {}))
        self._epoch = ckpt.get("epoch")
        self._model = model
        logger.info("Skin model loaded (epoch %s) on %s", self._epoch, device)

    # ------------------------------------------------------------------ inference
    def predict(self, image_bytes: bytes, top_k: int = 3) -> Prediction:
        self.ensure_loaded()
        import torch

        try:
            # Same steps as training/evaluation: open, convert to RGB, eval transform, softmax.
            with Image.open(io.BytesIO(image_bytes)) as im:
                rgb = im.convert("RGB")
            x = self._transform(rgb).unsqueeze(0).to(self._device)
            with torch.inference_mode():
                probs = torch.softmax(self._model(x), dim=1)[0].cpu().tolist()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Skin prediction failed")
            raise PredictionError("inference failed") from exc

        scores = dict(zip(self._classes, probs))
        top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return Prediction(
            scores=scores,
            top=top,
            labels={c: self._labels.get(c, c) for c in self._classes},
            architecture="EfficientNet-B0",
            trained_epoch=self._epoch,
            classes=self._classes,
        )


_predictor: SkinPredictor | None = None
_predictor_lock = threading.Lock()


def get_skin_predictor() -> SkinPredictor:
    """Process-wide predictor, also used as a FastAPI dependency (tests override it)."""
    global _predictor
    with _predictor_lock:
        if _predictor is None:
            _predictor = SkinPredictor(settings.skin_model_dir, settings.ml_dir)
        return _predictor
