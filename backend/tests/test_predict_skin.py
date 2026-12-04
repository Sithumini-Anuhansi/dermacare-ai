"""Tests for POST /api/predict/skin.

The model used here is an UNTRAINED EfficientNet-B0 with random weights, saved in a temporary folder.
It exists only to exercise the API, the loading code and the preprocessing path. Its predictions are
meaningless and nothing here says anything about the accuracy of the real trained model.
"""

import io
import json
import sys

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.config import settings
from app.main import app
from app.schemas.predict import DISCLAIMER
from app.services.skin_prediction import SkinPredictor, get_skin_predictor

URL = "/api/predict/skin"

if str(settings.ml_dir) not in sys.path:
    sys.path.append(str(settings.ml_dir))
from preprocessing.transforms import get_eval_transform  # noqa: E402
from training.config import CLASS_DESCRIPTIONS, CLASSES  # noqa: E402
from training.model import build_model  # noqa: E402


def make_image(fmt="PNG", size=(300, 260), color=(200, 150, 120)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


def write_model_dir(path, *, config=None, classes=None, mapping_classes=None, arch="efficientnet_b0"):
    torch.manual_seed(0)
    model = build_model(len(CLASSES), pretrained=False)
    torch.save(
        {
            "model_state": model.state_dict(),
            "arch": arch,
            "classes": classes or CLASSES,
            "image_size": 224,
            "config": config or {"limit_samples": None},
            "epoch": 3,
            "val_metrics": {},
        },
        path / "best_model.pt",
    )
    (path / "class_mapping.json").write_text(
        json.dumps({"classes": mapping_classes or CLASSES, "descriptions": CLASS_DESCRIPTIONS}), encoding="utf-8"
    )
    return path


@pytest.fixture(scope="module")
def good_model_dir(tmp_path_factory):
    return write_model_dir(tmp_path_factory.mktemp("untrained_skin_model"))


@pytest.fixture
def client_for():
    """Returns a function that builds a TestClient using the model in the given folder."""

    def build(model_dir):
        app.dependency_overrides[get_skin_predictor] = lambda: SkinPredictor(model_dir, settings.ml_dir)
        return TestClient(app)

    yield build
    app.dependency_overrides.clear()


def post(client, data, name="a.png", ctype="image/png"):
    return client.post(URL, files={"file": (name, data, ctype)})


# --------------------------------------------------------------------------- success path
def test_successful_prediction_structure(client_for, good_model_dir):
    res = post(client_for(good_model_dir), make_image())
    assert res.status_code == 200, res.text
    body = res.json()

    assert body["experimental"] is True
    assert body["disclaimer"] == DISCLAIMER
    assert "not a medical diagnosis" in body["disclaimer"]
    assert body["filename"] == "a.png"

    top = body["top_predictions"]
    assert len(top) == 3
    confs = [t["confidence"] for t in top]
    assert confs == sorted(confs, reverse=True)
    assert body["predicted_class"] == top[0]

    scores = body["all_scores"]
    assert list(scores) == CLASSES
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-3)
    assert all(0 <= v <= 1 for v in scores.values())
    assert top[0]["confidence"] == max(scores.values())
    assert top[0]["label"] == CLASS_DESCRIPTIONS[top[0]["class_code"]]
    assert body["model"]["classes"] == CLASSES


@pytest.mark.parametrize("fmt,name,ctype", [("JPEG", "a.jpg", "image/jpeg"), ("WEBP", "a.webp", "image/webp")])
def test_other_formats_accepted(client_for, good_model_dir, fmt, name, ctype):
    assert post(client_for(good_model_dir), make_image(fmt), name, ctype).status_code == 200


def test_scores_match_training_preprocessing(client_for, good_model_dir):
    """The API must give the same scores as running the training-time transform and model directly."""
    img_bytes = make_image("PNG", (320, 280), (180, 120, 100))
    api = post(client_for(good_model_dir), img_bytes).json()["all_scores"]

    ckpt = torch.load(good_model_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model = build_model(len(CLASSES), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    x = get_eval_transform(224)(Image.open(io.BytesIO(img_bytes)).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        expected = torch.softmax(model(x), dim=1)[0].tolist()

    for code, p in zip(CLASSES, expected):
        assert api[code] == pytest.approx(p, abs=1e-5)


# --------------------------------------------------------------------------- model problems
def test_missing_model_returns_503_without_leaking_paths(client_for, tmp_path):
    res = post(client_for(tmp_path), make_image())
    assert res.status_code == 503
    detail = res.json()["detail"]
    assert detail["code"] == "model_unavailable"
    assert str(tmp_path) not in detail["message"]


def test_corrupt_checkpoint_returns_503(client_for, tmp_path):
    (tmp_path / "best_model.pt").write_bytes(b"not a checkpoint")
    (tmp_path / "class_mapping.json").write_text(json.dumps({"classes": CLASSES}), encoding="utf-8")
    assert post(client_for(tmp_path), make_image()).status_code == 503


def test_development_checkpoint_is_refused(client_for, tmp_path):
    write_model_dir(tmp_path, config={"limit_samples": 192})
    assert post(client_for(tmp_path), make_image()).status_code == 503


def test_class_mismatch_is_refused(client_for, tmp_path):
    write_model_dir(tmp_path, mapping_classes=list(reversed(CLASSES)))
    assert post(client_for(tmp_path), make_image()).status_code == 503


def test_prediction_error_returns_500(client_for, good_model_dir, monkeypatch):
    def broken(_):
        raise RuntimeError("boom")

    predictor = SkinPredictor(good_model_dir, settings.ml_dir)
    predictor.ensure_loaded()
    monkeypatch.setattr(predictor, "_transform", broken)
    app.dependency_overrides[get_skin_predictor] = lambda: predictor
    res = post(TestClient(app), make_image())
    app.dependency_overrides.clear()
    assert res.status_code == 500
    assert res.json()["detail"]["code"] == "prediction_failed"
    assert "boom" not in res.text


# --------------------------------------------------------------------------- input validation
# These use a folder with no model: a 4xx (not 503) proves validation runs before the model is touched.
def test_invalid_inputs_rejected_before_model(client_for, tmp_path):
    c = client_for(tmp_path)

    r = post(c, b"this is not an image", "a.jpg", "image/jpeg")
    assert r.status_code == 422 and r.json()["detail"]["code"] == "invalid_image"

    r = post(c, make_image("GIF"), "a.gif", "image/gif")
    assert r.status_code == 415 and r.json()["detail"]["code"] == "unsupported_type"

    r = post(c, make_image("PNG", (100, 300)))
    assert r.status_code == 422 and r.json()["detail"]["code"] == "image_too_small"

    r = post(c, make_image() + b"\0" * (10 * 1024 * 1024))
    assert r.status_code == 413 and r.json()["detail"]["code"] == "file_too_large"

    r = post(c, b"")
    assert r.status_code == 422 and r.json()["detail"]["code"] == "empty_file"

    assert c.post(URL).status_code == 422  # no file field
