"""Descarga los modelos ONNX a models/ y verifica su integridad.

- MiniFASNetV2 (Apache-2.0): de minivision-ai/Silent-Face-Anti-Spoofing (HF: garciafido).
- YuNet (MIT): detector de rostros de OpenCV Zoo.
- anti-spoof-mn3 (MIT): MobileNetV3 de kprokofi, desde el catálogo de OpenVINO.
- Netra-FAS FLIP_v2 (sin licencia declarada, 345 MB): solo con --all y para pruebas internas.

Uso: python scripts/download_models.py [--all]

Cada archivo se compara contra su SHA-256 esperado. Si no coincide, se borra y el script termina con
error: un modelo distinto al esperado puede dar resultados sin sentido sin que nada lo avise.
"""

import argparse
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
    "anti-spoof-mn3.onnx": (
        "https://storage.openvinotoolkit.org/repositories/open_model_zoo/public/2022.1/anti-spoof-mn3/anti-spoof-mn3.onnx",
        # OpenVINO publica el SHA-384; este SHA-256 se calculó sobre un archivo que lo cumple.
        "c4c99af04603b62d7e44f6f4daeb33e0daeccc696008c0b1d62f6f5cebbb3262",
    ),
}

# Pesados o con condiciones de uso: se bajan solo si se piden con --all.
OPTIONAL_MODELS = {
    "netra-flip-v2.onnx": (
        "https://huggingface.co/Netra-Lab/Netra-FAS/resolve/368f1ba088fa1797c5276f1ee6a5e0b1e3d45ed2/FLIP_v2/model.onnx",
        # Publicado en FLIP_v2/model.json del mismo repo.
        "6edbd64227c8a9c1a3ad232af23a5851f98debc9f38e1f2a5bc5ba33f06397a2",
    ),
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Descarga y verifica los modelos.")
    ap.add_argument("--all", action="store_true", help="incluye Netra-FAS FLIP_v2 (345 MB)")
    models = MODELS | OPTIONAL_MODELS if ap.parse_args().all else MODELS
    dest = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    os.makedirs(dest, exist_ok=True)
    failed = []
    for name, (url, expected) in models.items():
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
