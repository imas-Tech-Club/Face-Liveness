"""Tests de los clasificadores, con una sesión ONNX simulada: no necesitan los modelos."""

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import app.liveness as liveness
from app.liveness import CLASSIFIERS, LivenessEngine, crop_square_padded

BOX = (200, 150, 100, 120)
B, G, R = 10, 100, 200


class FakeSession:
    """Reemplaza a onnxruntime: guarda la entrada y devuelve la salida que se le indica."""

    output = np.zeros((1, 3), np.float32)

    def __init__(self, path, providers=None):
        self.path = path

    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def run(self, _, inputs):
        self.received = inputs["input"]
        return [self.output]


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(liveness.ort, "InferenceSession", FakeSession)
    for cls in CLASSIFIERS.values():
        (tmp_path / cls.filename).touch()
    return str(tmp_path)


@pytest.fixture
def image():
    """Imagen de un solo color, con los tres canales distintos para detectar BGR/RGB invertidos."""
    return np.full((480, 640, 3), (B, G, R), np.uint8)


# Valores esperados escritos a mano, según la documentación de cada modelo.
@pytest.mark.parametrize(
    ("name", "size", "channels"),
    [
        ("minifasnet_v2", 80, (10.0, 100.0, 200.0)),
        ("anti_spoof_mn3", 128, (0.77383, -0.34708, -1.77879)),
        ("netra_flip_v2", 224, (1.30705, -0.28501, -1.63015)),
    ],
)
def test_preprocess_shape_color_and_range(models_dir, image, name, size, channels):
    tensor = CLASSIFIERS[name](models_dir).preprocess(image, BOX)
    assert tensor.shape == (1, 3, size, size)
    assert tensor.dtype == np.float32
    for channel, expected in enumerate(channels):
        assert tensor[0, channel] == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("name", CLASSIFIERS)
@pytest.mark.parametrize("box", [(0, 0, 90, 120), (560, 370, 80, 110), (0, 0, 640, 480)])
def test_preprocess_accepts_faces_at_the_border(models_dir, image, name, box):
    tensor = CLASSIFIERS[name](models_dir).preprocess(image, box)
    assert np.isfinite(tensor).all()


@pytest.mark.parametrize(
    ("name", "output", "expected"),
    [
        ("minifasnet_v2", [[0.0, np.log(3.0), 0.0]], 0.6),  # logits, real = índice 1
        ("anti_spoof_mn3", [[0.8, 0.2]], 0.8),  # probabilidades, real = índice 0
        ("netra_flip_v2", [0.7], 0.7),  # un solo valor por imagen
    ],
)
def test_real_probability_reads_each_output(models_dir, image, monkeypatch, name, output, expected):
    monkeypatch.setattr(FakeSession, "output", np.array(output, np.float32))
    assert CLASSIFIERS[name](models_dir).predict_crop(image, BOX) == pytest.approx(expected)


def test_square_crop_pads_outside_the_image_with_black(image):
    crop = crop_square_padded(image, (0, 0, 100, 100), 2.0, 200)
    assert (crop[:49, :] == 0).all() and (crop[:, :49] == 0).all()
    assert (crop[51:, 51:] == (B, G, R)).all()


@pytest.mark.parametrize("name", CLASSIFIERS)
def test_engine_uses_the_chosen_model(models_dir, name):
    assert type(LivenessEngine(models_dir, model=name).classifier) is CLASSIFIERS[name]


def test_engine_rejects_unknown_model(models_dir):
    with pytest.raises(ValueError, match="minifasnet_v2"):
        LivenessEngine(models_dir, model="no_existe")


def test_missing_file_says_how_to_download_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_models.py"):
        LivenessEngine(str(tmp_path))


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, "minifasnet_v2"), ("anti_spoof_mn3", "anti_spoof_mn3"), ("no_existe", None)],
)
def test_model_is_chosen_by_environment_variable(value, expected):
    env = {k: v for k, v in os.environ.items() if k != "LIVENESS_MODEL"}
    if value:
        env["LIVENESS_MODEL"] = value
    code = "import app.liveness as m; print(m.MODEL)"
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    if expected:
        assert result.stdout.strip() == expected
    else:
        assert result.returncode != 0
        assert "LIVENESS_MODEL desconocido" in result.stderr
