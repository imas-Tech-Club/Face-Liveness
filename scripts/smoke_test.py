"""Prueba rápida: corre cada modelo descargado sobre una imagen.
Uso: python scripts/smoke_test.py [ruta]
Sin ruta usa la foto de ejemplo 'astronaut' de scikit-image (persona real, foto digital)."""

import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.liveness import CLASSIFIERS, LivenessEngine  # noqa: E402

if len(sys.argv) > 1:
    img = cv2.imread(sys.argv[1])
else:
    from skimage import data

    img = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)

for name in CLASSIFIERS:
    try:
        engine = LivenessEngine(model=name)
    except FileNotFoundError:
        print(f"{name:>15}: sin descargar")
        continue
    r = engine.predict(img)
    print(f"{name:>15}: {r.label} score={r.score:.3f} {r.latency_ms:.0f} ms")
