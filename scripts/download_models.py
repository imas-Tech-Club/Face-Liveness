"""Descarga los modelos ONNX a models/ (Apache-2.0) y verifica su integridad.

- MiniFASNetV2: exportación de minivision-ai/Silent-Face-Anti-Spoofing (HF: garciafido).
- YuNet: detector de rostros de OpenCV Zoo.

Cada archivo se compara contra su SHA-256 esperado. Si no coincide, se borra y el script termina con
error: un modelo distinto al esperado puede dar resultados sin sentido sin que nada lo avise.
"""

import hashlib
import os
import sys
import urllib.request

# nombre: (url, sha256 esperado)
MODELS = {
    "MiniFASNetV2.onnx": (
        "https://huggingface.co/garciafido/minifasnet-v2-anti-spoofing-onnx/resolve/main/minifasnet_v2.onnx",
        # Publicado en el README del modelo (models/README_hf.md).
        "d7b3cd9ba8a7ceb13baa8c4720902e27ca3112eff52f926c08804af6b6eecc7b",
    ),
    "face_detection_yunet_2023mar.onnx": (
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        # No está publicado: se tomó de la descarga del 2026-11-19.
        # Fija ese archivo, no prueba que sea el original.
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    dest = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    os.makedirs(dest, exist_ok=True)
    failed = []
    for name, (url, expected) in MODELS.items():
        path = os.path.join(dest, name)
        if os.path.exists(path):
            print("Ya existe", name)
        else:
            print("Descargando", name)
            urllib.request.urlretrieve(url, path)
        actual = sha256(path)
        if actual == expected:
            print("  verificado")
        else:
            os.remove(path)
            failed.append(name)
            print(f"  NO COINCIDE el SHA-256 (esperado {expected}, obtenido {actual}).")
            print("  Se borró el archivo.")
    if failed:
        print("Fallaron:", ", ".join(failed))
        print("Volvé a correr el script. Si sigue fallando, avisá al grupo.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
