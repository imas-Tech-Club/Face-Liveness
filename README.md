# Face Liveness Detection

Motor de detección de vida facial (face liveness) que busca distinguir a una persona real de intentos de suplantación
con fotos, pantallas o videos. Proyecto del club de alumnos de Informática de UADE.

## Estado

Prototipo en desarrollo: hay un motor, una API REST y una demo web que se pueden correr.

**Todavía no sirve para validar identidades.** En las primeras pruebas, con una muestra muy chica, el modelo actual
aceptó como reales todas las fotos mostradas en la pantalla de un celular. La etapa en curso es medirlo con un set de
prueba propio y mejorarlo.

## Qué se está construyendo

Tres capas separadas. Cada una se empieza cuando la anterior está completa y probada:

1. **Motor de liveness** (en curso): detecta el rostro, lo recorta y lo clasifica como real o ataque a partir de los
   cuadros de la cámara. La API REST y la demo web lo usan.
2. **Servidor MCP** (pendiente): expone el motor como una herramienta que puede llamar cualquier LLM compatible.
3. **Agente** (pendiente): conversa con el usuario y pide la verificación solo a través del servidor MCP. La
   aprobación depende del resultado del motor, nunca del texto que genere el LLM.

- **Ataques cubiertos:** foto impresa, y foto o video mostrado en un celular o un monitor.
- **Objetivos del motor:** menos de 500 ms por decisión en CPU, menos del 10 % de personas reales rechazadas (BPCER) y
  como máximo un 10 % de ataques aceptados de cada tipo (APCER).
- **Fuera de alcance:** máscaras, deepfakes, inyección de imágenes o cámaras virtuales, desafío activo (parpadeo o
  giro) y SDK en el cliente.

Las limitaciones y el tratamiento de las imágenes están en [docs/LIMITACIONES.md](docs/LIMITACIONES.md).

## Cómo correrlo

Hace falta Python 3.12 y conexión a internet para instalar las dependencias y bajar los modelos. Los comandos se corren
desde la raíz del repo.

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts/download_models.py
.venv\Scripts\python -m uvicorn app.main:app
```

**Linux:**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/download_models.py
.venv/bin/python -m uvicorn app.main:app
```

Abrir <http://127.0.0.1:8000> y permitir el uso de la cámara. La documentación interactiva de la API queda en
<http://127.0.0.1:8000/docs>.

### Llamar a la API

```bash
curl -F "frame=@foto.jpg" http://127.0.0.1:8000/liveness
```

En PowerShell, usar `curl.exe` en lugar de `curl`. La respuesta tiene esta forma:

```json
{"score": 0.9988, "label": "real", "latency_ms": 56.0}
```

`label` puede ser `real`, `attack` o `no_face`. Si se manda además un campo `session_id`, el score es el promedio de
los últimos cuadros de esa sesión.

### Cambiar de modelo

El modelo se elige con la variable de entorno `LIVENESS_MODEL`:

| Valor | Modelo | Descarga |
|---|---|---|
| `minifasnet_v2` (por defecto) | MiniFASNetV2 | Incluida |
| `anti_spoof_mn3` | anti-spoof-mn3 | Incluida, 12 MB |
| `netra_flip_v2` | Netra-FAS FLIP_v2 | Aparte, 345 MB: `scripts/download_models.py --all` |

En PowerShell:

```powershell
$env:LIVENESS_MODEL = "anti_spoof_mn3"
.venv\Scripts\python -m uvicorn app.main:app
```

En Linux:

```bash
LIVENESS_MODEL=anti_spoof_mn3 .venv/bin/python -m uvicorn app.main:app
```

Netra-FAS no declara licencia: se usa solo para pruebas internas. La comparación entre los tres está en
[docs/relevamiento-modelos.md](docs/relevamiento-modelos.md).

### Tests y lint

En Linux, reemplazar `.venv\Scripts\python` por `.venv/bin/python`.

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python -m pip install ruff
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m ruff format --check .
```
