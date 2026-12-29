# Relevamiento de modelos anti-spoofing

- **Tarea:** `FLC-37`. **Fecha:** 2026-12-29.
- **Estado:** candidatos confirmados e integrados al motor.
- **Alcance:** las métricas de "Comparación" son las que declara cada autor, medidas con datos distintos, y no se pueden
  comparar entre sí. Lo que medimos nosotros está en "Primera prueba".

## Candidatos

1. **Netra-FAS, variante `FLIP_v2`:** la apuesta por precisión. **No declara licencia:** se usa solo para pruebas internas y
   sus pesos no se redistribuyen. Antes de cualquier otro uso hay que pedirles permiso a los autores.
2. **`anti-spoof-mn3`:** la opción liviana, con licencia MIT declarada.

Los dos tienen ONNX publicado y son de familias distintas a MiniFASNet, y entre sí.

## Comparación

APCER: ataques aceptados. BPCER: personas reales rechazadas.

| Modelo | Familia | Tamaño ONNX | Licencia declarada | Datos de entrenamiento | Lo que declara el autor |
|---|---|---|---|---|---|
| [Netra-FAS `FLIP_v2`](https://huggingface.co/Netra-Lab/Netra-FAS) | Transformer (CLIP ViT-B/16) | 345 MB | **Ninguna** | CASIA-FASD, MSU-MFSD, OULU-NPU, LCC-FASD, SiW, CelebA-Spoof | En datos reales propios: AUC 97,3 %, EER 7,3 %. En 25 videos públicos reales rechazó 9 |
| [`anti-spoof-mn3`](https://github.com/openvinotoolkit/open_model_zoo/tree/master/models/public/anti-spoof-mn3) | Convolucional (MobileNetV3) | 12 MB | MIT | CelebA-Spoof | En su dataset: APCER 0,7 %, BPCER 6,9 %. En otro (LCC-FASD): APCER 17,3 %, BPCER 15,4 % |
| [`dinov2_Liveness_detection_v2.2.3`](https://huggingface.co/nguyenkhoa/dinov2_Liveness_detection_v2.2.3) | Transformer (DINOv2 small) | 89 MB ([conversión de un tercero](https://huggingface.co/jdp8/dinov2_Liveness_detection_v2.2.3)) | Ninguna en esta versión | No los informa | APCER 18,3 %, BPCER 0,9 % |
| [`face-antispoofing-resnet18`](https://huggingface.co/haroonx02/face-antispoofing-resnet18) | Convolucional (ResNet-18) | 22 MB | No comercial | Parte de CelebA-Spoof | APCER 26,2 %, BPCER 1,7 % |
| [`face-antispoof-onnx`](https://github.com/facenox/face-antispoof-onnx) | **MiniFASNet** (V2-SE, 128×128) | 1,9 MB | Apache-2.0 | CelebA-Spoof | En su dataset: acierta 98,2 %. No publica prueba en otros datos |

## Por qué estos dos

### Netra-FAS `FLIP_v2`

- **A favor:** es el único que informa resultados con imágenes reales ajenas a los datasets de laboratorio, y es claro
  con sus límites. Se entrenó con seis datasets. La versión anterior (`FLIP`) declara haber aceptado 0 % de las
  repeticiones en iPad, que es el ataque que hoy no frenamos.
- **En contra:**
  - **Sin licencia no hay un permiso de uso explícito.** La ficha la tiene como pendiente. La base, el
    [FLIP original](https://github.com/koushiksrivats/FLIP), tampoco tiene archivo de licencia en su repo.
  - **Latencia justa.** Informan 210 ms por cara para `FLIP`, de la misma arquitectura, en un procesador de servidor con
    4 hilos. En una notebook puede tardar más: hay que medirlo contra los 500 ms.
  - **Rechaza a muchas personas reales** con el umbral que trae (0,795). Habría que elegir el nuestro.
  - Es reciente, y sus datos de prueba son privados: nadie más verificó los números.

### `anti-spoof-mn3`

- **A favor:** licencia clara, 3 millones de parámetros, ONNX en el catálogo OpenVINO de Intel. Por tamaño debería
  sobrar margen de latencia. Sirve de control: muestra si alcanza con cambiar de familia sin pagar un modelo grande.
- **En contra:** al cambiar de dataset deja pasar 17 % de los ataques, por encima de nuestro 10 %. Es probable que solo
  no alcance.

## Descartados

- **CDCN y DeepPixBiS**, las familias que nombraba la tarea: no encontré pesos utilizables. Los repos de
  [CDCN](https://github.com/ZitongYu/CDCN), su [versión PyTorch](https://github.com/voqtuyen/CDCN-Face-Anti-Spoofing.pytorch)
  y [DeepPixBiS](https://github.com/voqtuyen/deep-pix-bis-pad.pytorch) publican solo código, y el primero prohíbe el uso
  comercial. Hay unos [pesos sueltos de DeepPixBiS](https://huggingface.co/KhanhGiauTen/DeepPixBis) sin documentación.
- **`face-antispoof-onnx`:** es otro MiniFASNet, no una familia distinta. Queda como prueba barata: usa 128×128 en vez
  de 80×80 y ya está en ONNX.
- **`face-antispoofing-resnet18`:** su propio autor informa que acepta 1 de cada 4 ataques.
- **`dinov2_Liveness_detection`:** no dice con qué se entrenó y declara 18 % de ataques aceptados. Queda de suplente.
- **[FoundPAD](https://github.com/gurayozgur/FoundPAD):** hay que pedir los pesos por formulario.
- **[LMFD-PAD](https://github.com/meilfang/LMFD-PAD) y [CF-PAD](https://github.com/meilfang/CF-PAD):** licencia no
  comercial (CC BY-NC-SA) y sin ONNX.
- **SDK comerciales** (KBY-AI, MiniAiLive, Recognito): productos cerrados.

## Licencia de los datos

Los dos candidatos se entrenaron con [CelebA-Spoof](https://github.com/ZhangYuanhan-AI/CelebA-Spoof), que solo permite
**investigación no comercial** y prohíbe explotar comercialmente los datos derivados. No está claro si eso alcanza a los
pesos entrenados, aunque el modelo tenga licencia MIT. Para un proyecto académico no parece un obstáculo. Si alguna vez se
ofrece como producto, hay que consultarlo antes.

## Primera prueba (2026-12-29)

Los tres modelos corren en el motor (`FLC-5`). Se probaron con 14 fotos: 7 reales y 7 de una pantalla de celular, de una
sola persona, con una webcam y a contraluz. Umbral de 0,5 para todos.

| Modelo | Reales rechazadas | Pantallas aceptadas | Latencia (mediana) |
|---|---|---|---|
| MiniFASNetV2 | 0 de 7 | 7 de 7 | 54 ms |
| `anti-spoof-mn3` | 7 de 7 | 0 de 7 | 55 ms |
| Netra-FAS `FLIP_v2` | 5 de 7 | 0 de 7 | 142 ms |

**Ninguno sirve todavía en estas condiciones.** Los dos nuevos frenan las pantallas, pero rechazan también a la persona
real. No alcanza para elegir ni para descartar:

- **No parece un error de integración.** El código de los autores de Netra-FAS rechaza 6 de las 7 reales con su umbral
  (0,795). Con una foto de retrato bien iluminada, los dos dan 0,99 o más.
- **La causa más probable es el contraluz** y el ruido de la webcam. Falta confirmarlo con fotos con buena luz.
- **`anti-spoof-mn3` no se arregla con el umbral:** los scores de reales y pantallas se superponen. Tampoco cambiando el
  recorte o el orden de los colores.
- **Netra-FAS sí ordena bien** algunos casos (dos reales, 0,66 y 0,998), y todas las pantallas dan casi 0. Pero es
  sensible a la posición de la cara: mover el recuadro 3 píxeles llevó un score de 0,75 a 0,20.

## Cómo se prepara cada uno

| | MiniFASNetV2 | `anti-spoof-mn3` | `FLIP_v2` |
|---|---|---|---|
| Entrada | 80×80 | 128×128 | 224×224 |
| Color | BGR, 0–255 | RGB, con media y escala propias | RGB, con media y escala de ImageNet |
| Recorte | 2,7 × la cara | 1,1 × el ancho y 1,05 × el alto | Cuadrado de 1,2 × la cara, relleno negro |
| Salida | 3 clases, real = 1 | 2 probabilidades, real = 0 | Un valor: probabilidad de real |

## Próximos pasos

- Repetir la prueba con buena luz y más personas.
- La decisión se toma con el set propio (`FLC-39`). Si ninguno cumple, se activa la contingencia (`FLC-13`).
