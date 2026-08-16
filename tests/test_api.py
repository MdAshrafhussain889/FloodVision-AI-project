import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "07_deployment"))

# Stub model loaders on the REAL pipeline module BEFORE importing api, so the
# API test suite runs without GPU/models. Loaders are functions, not module-level
# calls, so no models are ever touched.
sys.path.insert(0, str(_ROOT / "07_deployment"))
import pipeline  # noqa: E402

pipeline.load_classifier = lambda: None
pipeline.load_segmenter = lambda: None
pipeline.load_detector = lambda: None
pipeline.load_victim_classifier = lambda: None

from api import app  # noqa: E402

client = TestClient(app)


class TestHealth:
    def test_health_ok(self):
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["models_loaded"] == "0/4"
        assert body["models"]["classifier"] is False


class TestInferenceValidation:
    def test_missing_file_is_422(self):
        r = client.post("/api/inference")
        assert r.status_code == 422

    def test_wrong_content_type_is_400(self):
        r = client.post(
            "/api/inference",
            files={"file": ("data.txt", b"not an image", "text/plain")},
        )
        assert r.status_code == 400

    def test_invalid_image_bytes_is_400(self):
        r = client.post(
            "/api/inference",
            files={"file": ("x.png", b"garbage", "image/png")},
        )
        assert r.status_code == 400

    def test_disallowed_extension_is_400(self):
        r = client.post(
            "/api/inference",
            files={"file": ("x.exe", b"nope", "image/png")},
        )
        assert r.status_code == 400

    def test_oversized_file_is_413(self):
        r = client.post(
            "/api/inference",
            files={"file": ("x.png", b"a" * (10 * 1024 * 1024 + 1), "image/png")},
        )
        assert r.status_code == 413

    def test_missing_models_returns_503(self):
        # Valid image but all models stubbed to None -> pipeline error -> 503.
        buf = b""
        from PIL import Image
        import io

        im = Image.new("RGB", (64, 64))
        with io.BytesIO() as f:
            im.save(f, format="PNG")
            buf = f.getvalue()
        r = client.post(
            "/api/inference",
            files={"file": ("x.png", buf, "image/png")},
        )
        assert r.status_code == 503


class TestAuthToken:
    def test_token_enforced_when_configured(self, monkeypatch):
        import api

        api.API_TOKEN = "sekrit"
        try:
            ok = client.get("/api/health")
            assert ok.status_code == 200  # health stays open
            r = client.post(
                "/api/inference",
                files={"file": ("x.txt", b"nope", "image/png")},
            )
            assert r.status_code == 401  # blocked before validation
            r2 = client.post(
                "/api/inference",
                headers={"Authorization": "Bearer wrong"},
                files={"file": ("x.txt", b"nope", "image/png")},
            )
            assert r2.status_code == 401
            r3 = client.post(
                "/api/inference",
                headers={"Authorization": "Bearer sekrit"},
                files={"file": ("x.txt", b"nope", "text/plain")},
            )
            assert r3.status_code == 400  # passed auth, failed content-type
        finally:
            api.API_TOKEN = ""
