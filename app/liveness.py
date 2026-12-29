"""Pipeline de liveness pasivo: detección de rostro -> clasificador (ONNX) -> decisión.

El motor detecta la cara y decide según el umbral. Cada clasificador sabe cómo recortarla, cómo
preparar la entrada y cómo leer su salida, así que se puede cambiar de modelo sin tocar la API ni la
evaluación. Se elige con la variable de entorno LIVENESS_MODEL.
"""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
# Divisor de píxeles de MiniFASNet: 1.0 (rango 0-255, como el repo original) o 255.0 (según README
# de HF). Lo correcto es 1.0: con 255.0 el modelo da siempre la misma clase.
PIXEL_DIV = float(os.getenv("LIVENESS_PIXEL_DIV", "1.0"))
INPUT_SIZE = 80
YUNET_FILE = "face_detection_yunet_2023mar.onnx"
THRESHOLD = float(os.getenv("LIVENESS_THRESHOLD", "0.5"))

Box = tuple[int, int, int, int]  # x, y, ancho, alto


@dataclass
class Result:
    label: str  # "real" | "attack" | "no_face"
    score: float  # probabilidad de "real"
    latency_ms: float


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def crop_scaled(img: np.ndarray, box: Box, scale: float) -> np.ndarray:
    """Recorta alrededor del bbox ampliado `scale` veces (limitado a la imagen), a 80x80."""
    h, w = img.shape[:2]
    x, y, bw, bh = box
    scale = min((h - 1) / bh, (w - 1) / bw, scale)
    nw, nh = bw * scale, bh * scale
    cx, cy = x + bw / 2, y + bh / 2
    x1 = max(0, cx - nw / 2)
    y1 = max(0, cy - nh / 2)
    x2 = min(w - 1, cx + nw / 2)
    y2 = min(h - 1, cy + nh / 2)
    crop = img[int(y1) : int(y2) + 1, int(x1) : int(x2) + 1]
    return cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE))


def crop_square_padded(img: np.ndarray, box: Box, scale: float, size: int) -> np.ndarray:
    """Recorta un cuadrado de `scale` veces el lado mayor del bbox; afuera va negro."""
    h, w = img.shape[:2]
    x, y, bw, bh = box
    side = max(1, round(max(bw, bh) * scale))
    x1, y1 = round(x + bw / 2 - side / 2), round(y + bh / 2 - side / 2)
    out = np.zeros((side, side, 3), img.dtype)
    ix1, iy1, ix2, iy2 = max(x1, 0), max(y1, 0), min(x1 + side, w), min(y1 + side, h)
    out[iy1 - y1 : iy2 - y1, ix1 - x1 : ix2 - x1] = img[iy1:iy2, ix1:ix2]
    # Al achicar, INTER_AREA evita el aliasing que INTER_CUBIC de OpenCV no filtra.
    interpolation = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    return cv2.resize(out, (size, size), interpolation=interpolation)


class Classifier(ABC):
    """Modelo que estima la probabilidad de que una cara ya detectada sea real."""

    filename: str

    def __init__(self, models_dir: str = MODELS_DIR):
        path = os.path.join(models_dir, self.filename)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Falta {path}. Corré `python scripts/download_models.py` (ver README)."
            )
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    @abstractmethod
    def preprocess(self, img: np.ndarray, box: Box) -> np.ndarray:
        """Recorta la cara de la imagen (BGR) y arma la entrada del modelo, en NCHW."""

    @abstractmethod
    def real_probability(self, output: np.ndarray) -> float:
        """Traduce la salida del modelo para una imagen a la probabilidad de "real"."""

    def predict_crop(self, img: np.ndarray, box: Box) -> float:
        output = self.session.run(None, {self.input_name: self.preprocess(img, box)})[0]
        return self.real_probability(output[0])


class MiniFASNetV2(Classifier):
    """Silent-Face-Anti-Spoofing. Entrada BGR en 0-255; salida de 3 clases (índice 1 = real)."""

    filename = "MiniFASNetV2.onnx"
    scale = 2.7

    def preprocess(self, img: np.ndarray, box: Box) -> np.ndarray:
        crop = crop_scaled(img, box, self.scale)
        return (crop.astype(np.float32) / PIXEL_DIV).transpose(2, 0, 1)[None]

    def real_probability(self, output: np.ndarray) -> float:
        return float(_softmax(output)[1])


class AntiSpoofMN3(Classifier):
    """MobileNetV3 de kprokofi. Entrada RGB normalizada; salida: probabilidades [real, ataque]."""

    filename = "anti-spoof-mn3.onnx"
    size = 128
    # Ampliación del bbox (ancho, alto) que usa la demo del repo original.
    expand = (1.1, 1.05)
    mean = np.array([151.2405, 119.5950, 107.8395], np.float32)
    std = np.array([63.0105, 56.4570, 55.0035], np.float32)

    def preprocess(self, img: np.ndarray, box: Box) -> np.ndarray:
        x, y, bw, bh = box
        dw, dh = bw * (self.expand[0] - 1) / 2, bh * (self.expand[1] - 1) / 2
        crop = img[max(int(y - dh), 0) : int(y + bh + dh), max(int(x - dw), 0) : int(x + bw + dw)]
        crop = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        return ((rgb - self.mean) / self.std).transpose(2, 0, 1)[None]

    def real_probability(self, output: np.ndarray) -> float:
        return float(output[0])


class NetraFlipV2(Classifier):
    """Netra-FAS FLIP_v2 (CLIP ViT-B/16). Entrada RGB normalizada; salida: probabilidad de real.

    El modelo no declara licencia: es solo para pruebas internas (ver docs/relevamiento-modelos.md).
    """

    filename = "netra-flip-v2.onnx"
    size = 224
    scale = 1.2
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)

    def preprocess(self, img: np.ndarray, box: Box) -> np.ndarray:
        crop = crop_square_padded(img, box, self.scale, self.size)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        return ((rgb - self.mean) / self.std).transpose(2, 0, 1)[None]

    def real_probability(self, output: np.ndarray) -> float:
        return float(output)


CLASSIFIERS: dict[str, type[Classifier]] = {
    "minifasnet_v2": MiniFASNetV2,
    "anti_spoof_mn3": AntiSpoofMN3,
    "netra_flip_v2": NetraFlipV2,
}


def classifier_class(name: str) -> type[Classifier]:
    if name not in CLASSIFIERS:
        raise ValueError(
            f"LIVENESS_MODEL desconocido: {name!r}. Opciones: {', '.join(CLASSIFIERS)}."
        )
    return CLASSIFIERS[name]


MODEL = os.getenv("LIVENESS_MODEL", "minifasnet_v2")
classifier_class(MODEL)  # un nombre equivocado falla al arrancar y no en el primer pedido


class LivenessEngine:
    def __init__(
        self, models_dir: str = MODELS_DIR, threshold: float = THRESHOLD, model: str = MODEL
    ):
        self.threshold = threshold
        yunet_path = os.path.join(models_dir, YUNET_FILE)
        # YuNet (preferido); si falta el archivo, se usa Haar como respaldo.
        self.yunet = (
            cv2.FaceDetectorYN.create(yunet_path, "", (320, 320), 0.7, 0.3, 5000)
            if os.path.exists(yunet_path) and not os.getenv("LIVENESS_USE_HAAR")
            else None
        )
        self.detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.classifier = classifier_class(model)(models_dir)

    def detect_face(self, img: np.ndarray):
        if self.yunet is not None:
            h, w = img.shape[:2]
            self.yunet.setInputSize((w, h))
            _, faces = self.yunet.detect(img)
            if faces is None or len(faces) == 0:
                return None
            f = max(faces, key=lambda r: r[2] * r[3])
            x, y, bw, bh = (int(v) for v in f[:4])
            x, y = max(x, 0), max(y, 0)
            bw, bh = min(bw, w - x), min(bh, h - y)
            return (x, y, bw, bh) if bw > 10 and bh > 10 else None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        if len(faces) == 0:
            return None
        return tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))

    def predict(self, img: np.ndarray) -> Result:
        t0 = time.perf_counter()
        box = self.detect_face(img)
        if box is None:
            return Result("no_face", 0.0, (time.perf_counter() - t0) * 1000)
        score = self.classifier.predict_crop(img, box)
        label = "real" if score >= self.threshold else "attack"
        return Result(label, score, (time.perf_counter() - t0) * 1000)
