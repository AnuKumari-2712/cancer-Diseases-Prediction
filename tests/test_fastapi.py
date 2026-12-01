"""
FastAPI ML Service Automated Tests
Tests /health, /model-info, /analytics, /predict, /gradcam, invalid uploads, and missing model handling.
"""

import io
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_service.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["model_version"] == "ImprovedHistoCNN_v2_Scratch"


def test_model_info_endpoint(client):
    resp = client.get("/model-info")
    assert resp.status_code == 200
    data = resp.json()
    assert data["pretrained_weights"] is False
    assert data["input_size"] == [160, 160]
    assert "evaluation_metrics" in data
    assert data["total_parameters"] > 0


def test_analytics_endpoint(client):
    resp = client.get("/analytics")
    assert resp.status_code == 200
    data = resp.json()
    assert "threshold_sweep" in data
    assert data["threshold_sweep"]["available"] is True
    assert len(data["threshold_sweep"]["points"]) >= 5
    assert "class_imbalance" in data
    assert "experiments" in data
    assert len(data["experiments"]) >= 2


def test_predict_real_benign_slide(client):
    sample = next((PROJECT_ROOT / "dataset" / "benign").glob("*.png"))
    with open(sample, "rb") as f:
        resp = client.post(
            "/predict",
            files={"file": (sample.name, f, "image/png")},
            data={"include_gradcam": "true"},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["predicted_class"] in ("Benign", "Malignant")
    assert 0.0 <= data["confidence"] <= 1.0
    assert data["gradcam_available"] is True
    assert "gradcam_overlay_b64" in data


def test_gradcam_endpoint(client):
    sample = next((PROJECT_ROOT / "dataset" / "malignant").glob("*.png"))
    with open(sample, "rb") as f:
        resp = client.post("/gradcam", files={"file": (sample.name, f, "image/png")})
    assert resp.status_code == 200
    data = resp.json()
    assert "original_image_b64" in data
    assert "gradcam_heatmap_b64" in data
    assert "gradcam_overlay_b64" in data


def test_reject_unsupported_format(client):
    resp = client.post(
        "/predict",
        files={"file": ("notes.txt", io.BytesIO(b"not an image"), "text/plain")},
    )
    assert resp.status_code == 400


def test_reject_corrupted_image(client):
    resp = client.post(
        "/predict",
        files={"file": ("broken.png", io.BytesIO(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20), "image/png")},
    )
    assert resp.status_code == 400


def test_reject_oversized_upload(client):
    huge = b"\x00" * (11 * 1024 * 1024)
    resp = client.post(
        "/predict",
        files={"file": ("huge.png", io.BytesIO(huge), "image/png")},
    )
    assert resp.status_code == 413


def test_missing_model_returns_503(client):
    from src.predict import ModelNotFoundError
    sample = next((PROJECT_ROOT / "dataset" / "benign").glob("*.png"))
    with patch("ml_service.main.predict_cancer", side_effect=ModelNotFoundError("Missing model")):
        with open(sample, "rb") as f:
            resp = client.post("/predict", files={"file": (sample.name, f, "image/png")})
    assert resp.status_code == 503
