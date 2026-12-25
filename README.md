# Deepfake Detector

A lightweight **Deepfake Image Detection** tool built with **TensorFlow/Keras** and **Tkinter**, supporting both an interactive desktop GUI and a batch-capable CLI.

## Features
- **Interactive Tkinter GUI (`gui/app.py`)**: Displays an aspect-ratio-preserved image preview, adjustable decision threshold slider, verdict badge (`REAL IMAGE` / `DEEPFAKE DETECTED`), confidence progress bar, raw deepfake score, and non-blocking background model loading & inference.
- **Command-Line Interface (`predict.py`)**: Analyze a single image (`--image`) or scan a folder (`--dir`, optional `--recursive`), configure the decision threshold (`--threshold`), and emit human-readable or structured JSON (`--json`) output.
- **Working-Directory Independent**: Uses resolved module paths so `predict.py`, `gui/app.py`, and package imports work cleanly regardless of your current working directory.
- **Clean Python API**: `predict_image(...)` returns `{label, confidence, raw_score, threshold}`.

## Project Structure
```text
deepfake_detector/
├── gui/
│   ├── __init__.py
│   └── app.py                      # Tkinter desktop application
├── model/
│   └── deepfake_model.h5           # Pre-trained MobileNetV2 Keras H5 model (224x224x3 -> 2 classes)
├── tests/
│   └── test_deepfake_detector.py   # Automated pytest suite
├── utils/
│   ├── __init__.py
│   └── preprocessing.py            # RGB loading, EXIF transpose, 224x224 resize, [-1, 1] scaling
├── image.png                       # Sample test image
├── predict.py                      # Inference core & CLI entrypoint
├── requirements.txt                # Verified Python dependencies
└── README.md
```

## Model & Preprocessing Details
- **Architecture**: `model/deepfake_model.h5` is a Keras `Sequential` classifier built on a `MobileNetV2` (`alpha=0.35`, `224x224x3`) backbone followed by `GlobalAveragePooling2D`, `Dense(100, relu)`, and `Dense(2, softmax)`.
- **Class Semantics**: Two-class softmax output where index `0` corresponds to `REAL` and index `1` corresponds to `DEEPFAKE` (`raw_score = P(deepfake)`).
- **Preprocessing (`utils/preprocessing.py`)**: Images are EXIF-oriented, 16-bit grayscale inputs are scaled cleanly to 8-bit, transparent `RGBA`/`P` images are alpha-composited onto a white background, converted to RGB, resized to `224x224` (bilinear), and normalized to `[-1.0, 1.0]` via `(pixel / 127.5) - 1.0`.
- **Legacy Keras 2.4 H5 Compatibility**: `predict.py` automatically handles loading legacy Keras 2.4 nested Teachable Machine `.h5` exports under modern TensorFlow 2.16+ / Keras 3 environments without requiring external model conversion.

## Setup
- **Python**: 3.10+ with `tkinter` included in the standard library (do **not** install the unrelated `tk` package from PyPI).
- **Install dependencies**:
```bash
pip install -r requirements.txt
```

## Usage

### Single Image Inference (CLI)
```bash
python predict.py --image image.png
python predict.py --image image.png --json
python predict.py --image image.png --threshold 0.70 --json
```

### Batch Directory Scanning (CLI)
```bash
python predict.py --dir path/to/images --json
python predict.py --dir path/to/images --recursive --threshold 0.60
```

### Desktop GUI
```bash
python gui/app.py
```

### Automated Tests
```bash
python -m pytest -v tests/test_deepfake_detector.py
```

## Honest Limitations & Disclaimer
- **Not Forensic Proof**: This tool is a simplified academic / educational screening prototype and **must not** be used as standalone forensic evidence or for high-stakes verification.
- **Dataset Distribution Dependence**: Model accuracy depends heavily on the training dataset distribution (image resolution, compression artifacts, lighting, face framing, and generator types). Generative AI and face-manipulation techniques evolve rapidly, and out-of-distribution real or synthetic images can produce confident false positives or false negatives.
- **No Face Localization**: The classifier scores the whole resized `224x224` frame rather than cropping detected faces first, so background clutter or aspect-ratio distortion can affect predictions.

## Author
Paarth Srivastava (`PaarthSuwi`)
