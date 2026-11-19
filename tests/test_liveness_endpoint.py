"""Tests del contrato de la API, con un motor simulado: no necesitan los modelos descargados."""

import uuid

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as api
from app.liveness import Result


class FakeEngine:
    """Reemplaza al motor real: devuelve los resultados que se le indican, en orden."""

    threshold = 0.5

    def __init__(self, results):
        self.results = list(results)

    def predict(self, img):
        return self.results.pop(0)


@pytest.fixture
def client():
    return TestClient(api.app)


@pytest.fixture
def use_engine(monkeypatch):
    """Instala un motor simulado con la lista de resultados dada."""

    def install(*results):
        monkeypatch.setattr(api, "_engine", FakeEngine(results))

    return install


def jpeg_bytes():
    ok, buf = cv2.imencode(".jpg", np.zeros((120, 160, 3), np.uint8))
    assert ok
    return buf.tobytes()


def post_frame(client, session_id=None, content=None):
    data = {"session_id": session_id} if session_id else {}
    files = {"frame": ("f.jpg", content if content is not None else jpeg_bytes(), "image/jpeg")}
    return client.post("/liveness", files=files, data=data)


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_liveness_returns_contract_fields(client, use_engine):
    use_engine(Result("real", 0.91234, 12.34))
    resp = post_frame(client)
    assert resp.status_code == 200
    assert resp.json() == {"score": 0.9123, "label": "real", "latency_ms": 12.3}


def test_liveness_attack_below_threshold(client, use_engine):
    use_engine(Result("attack", 0.2, 10.0))
    assert post_frame(client).json()["label"] == "attack"


def test_liveness_rejects_invalid_image(client, use_engine):
    use_engine()  # el motor no debería llegar a usarse
    resp = post_frame(client, content=b"esto no es una imagen")
    assert resp.status_code == 400


def test_liveness_requires_frame(client):
    resp = client.post("/liveness", data={})
    assert resp.status_code == 422


def test_liveness_no_face(client, use_engine):
    use_engine(Result("no_face", 0.0, 5.0))
    body = post_frame(client).json()
    assert body["label"] == "no_face"
    assert body["score"] == 0.0


def test_session_averages_scores(client, use_engine):
    # 0.9 y 0.3 promedian 0.6: por encima del umbral, la sesión queda "real"
    # aunque el último cuadro solo haya dado "attack".
    use_engine(Result("real", 0.9, 1.0), Result("attack", 0.3, 1.0))
    sid = str(uuid.uuid4())
    post_frame(client, session_id=sid)
    body = post_frame(client, session_id=sid).json()
    assert body["score"] == pytest.approx(0.6)
    assert body["label"] == "real"


def test_without_session_each_frame_is_independent(client, use_engine):
    use_engine(Result("real", 0.9, 1.0), Result("attack", 0.3, 1.0))
    post_frame(client)
    body = post_frame(client).json()
    assert body == {"score": 0.3, "label": "attack", "latency_ms": 1.0}


def test_no_face_does_not_enter_session_average(client, use_engine):
    use_engine(Result("real", 0.8, 1.0), Result("no_face", 0.0, 1.0), Result("real", 0.6, 1.0))
    sid = str(uuid.uuid4())
    post_frame(client, session_id=sid)
    assert post_frame(client, session_id=sid).json()["label"] == "no_face"
    assert post_frame(client, session_id=sid).json()["score"] == pytest.approx(0.7)
