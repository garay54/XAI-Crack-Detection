# XAI Crack Detection

Explainable AI utilities for interpreting YOLO-based crack detection and segmentation models with annotated predictions, EigenCAM, and LIME.

Herramientas de inteligencia artificial explicable para interpretar modelos YOLO de detección y segmentación de grietas mediante predicciones anotadas, EigenCAM y LIME.

| EigenCAM | LIME |
|---|---|
| ![EigenCAM example](docs/examples/eigencam-1.jpg) | ![LIME example](docs/examples/lime-1.jpg) |

## What this repository provides / Contenido

- Detection and segmentation overlays.
- EigenCAM activation maps gated by model detections.
- LIME explanations based on per-class YOLO confidence.
- A shared command-line interface with configurable model, input, output, and confidence.

The repository does **not** distribute trained checkpoints or datasets. Provide a YOLO checkpoint for which you have usage rights.

El repositorio **no** distribuye checkpoints entrenados ni datasets. Debes proporcionar un checkpoint YOLO sobre el cual tengas derechos de uso.

## Installation / Instalación

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage / Uso

Annotated detection or segmentation:

```bash
python -m xai_crack_detection.detect \
  --model models/best.pt \
  --input samples \
  --output outputs/detection \
  --confidence 0.5
```

EigenCAM:

```bash
python -m xai_crack_detection.eigencam \
  --model models/best.pt \
  --input samples \
  --output outputs/eigencam \
  --confidence 0.5
```

LIME:

```bash
python -m xai_crack_detection.lime_explain \
  --model models/best.pt \
  --input samples \
  --output outputs/lime \
  --confidence 0.5 \
  --samples 500
```

Each `--input` accepts one JPG/PNG image or a directory of images. Every command fails with a clear validation message when the model or input path is missing.

## Methodological note / Nota metodológica

These visualizations help inspect model behavior; they do not prove causal reasoning or model correctness. LIME approximates local behavior through perturbations, while EigenCAM visualizes activation structure from a selected internal layer.

Estas visualizaciones ayudan a inspeccionar el comportamiento del modelo, pero no demuestran razonamiento causal ni corrección. LIME aproxima el comportamiento local mediante perturbaciones y EigenCAM visualiza activaciones de una capa interna seleccionada.

## Validation / Validación

```bash
python -m compileall -q xai_crack_detection
python -m unittest discover -s tests -v
python -m xai_crack_detection.detect --help
```

## License / Licencia

[MIT](LICENSE)

