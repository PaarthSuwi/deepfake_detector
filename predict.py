"""Deepfake image inference API and command-line interface."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import h5py
import numpy as np

from utils.preprocessing import (
    DEFAULT_TARGET_SIZE,
    SUPPORTED_EXTENSIONS,
    load_and_preprocess_image,
)

DEFAULT_MODEL_PATH = REPO_ROOT / "model" / "deepfake_model.h5"
_MODEL_CACHE: Dict[Path, Any] = {}
_MODEL_LOCK = threading.Lock()


def _import_tensorflow():
    import tensorflow as tf

    return tf


def _build_functional_from_legacy_config(tf: Any, func_cfg: Dict[str, Any]) -> Any:
    """Reconstruct a Keras Functional graph from a legacy Keras 2 H5 config."""
    tensors: Dict[str, Any] = {}
    for layer_entry in func_cfg["layers"]:
        class_name = layer_entry["class_name"]
        cfg = dict(layer_entry["config"])
        name = cfg["name"]

        if class_name == "InputLayer":
            shape = tuple(cfg["batch_input_shape"][1:])
            tensors[name] = tf.keras.Input(
                shape=shape,
                dtype=cfg.get("dtype", "float32"),
                name=name,
            )
            continue

        if class_name == "DepthwiseConv2D":
            cfg.pop("groups", None)
        elif class_name == "BatchNormalization" and isinstance(cfg.get("axis"), list):
            cfg["axis"] = cfg["axis"][0]

        layer_cls = getattr(tf.keras.layers, class_name)
        layer = layer_cls.from_config(cfg)

        inbound_nodes = layer_entry["inbound_nodes"][0]
        if len(inbound_nodes) == 1:
            layer_input = tensors[inbound_nodes[0][0]]
        else:
            layer_input = [tensors[node[0]] for node in inbound_nodes]

        tensors[name] = layer(layer_input)

    inputs = [tensors[entry[0]] for entry in func_cfg["input_layers"]]
    outputs = [tensors[entry[0]] for entry in func_cfg["output_layers"]]
    return tf.keras.Model(
        inputs=inputs[0] if len(inputs) == 1 else inputs,
        outputs=outputs[0] if len(outputs) == 1 else outputs,
        name=func_cfg.get("name", "functional"),
    )


def _find_weight_datasets(group: h5py.Group) -> Dict[str, np.ndarray]:
    """Collect HDF5 weight datasets inside a layer group keyed by short weight name."""
    datasets: Dict[str, np.ndarray] = {}

    def _visitor(name: str, obj: Any) -> None:
        if isinstance(obj, h5py.Dataset):
            short_name = name.split("/")[-1].split(":")[0]
            datasets[short_name] = obj[()]

    group.visititems(_visitor)
    return datasets


def _assign_layer_weights(layer: Any, group: h5py.Group) -> None:
    """Assign weights from an HDF5 layer group matching each Keras variable by name."""
    if not layer.weights:
        return

    datasets = _find_weight_datasets(group)
    ordered_arrays: List[np.ndarray] = []
    for weight_var in layer.weights:
        var_key = weight_var.name.split("/")[-1].split(":")[0]
        if var_key not in datasets and var_key == "kernel" and "depthwise_kernel" in datasets:
            var_key = "depthwise_kernel"
        if var_key not in datasets:
            raise ValueError(
                f"Weight '{var_key}' for layer '{layer.name}' missing in HDF5 group "
                f"(available: {sorted(datasets)})"
            )
        ordered_arrays.append(datasets[var_key])

    layer.set_weights(ordered_arrays)


def _load_legacy_teachable_machine_h5(tf: Any, model_path: Path) -> Any:
    """Load nested Keras 2.4 Teachable Machine Sequential H5 models under Keras 3."""
    with h5py.File(model_path, "r") as h5_file:
        raw_config = h5_file.attrs.get("model_config")
        if raw_config is None:
            raise ValueError(f"Missing 'model_config' attribute in {model_path}")
        if isinstance(raw_config, bytes):
            raw_config = raw_config.decode("utf-8")
        model_cfg = json.loads(raw_config)

        top_layers = model_cfg.get("config", {}).get("layers", [])
        if (
            model_cfg.get("class_name") != "Sequential"
            or len(top_layers) < 3
            or top_layers[1].get("class_name") != "Sequential"
            or top_layers[2].get("class_name") != "Sequential"
        ):
            raise ValueError(f"Unsupported legacy H5 structure in {model_path}")

        seq1_cfg = top_layers[1]["config"]
        seq3_cfg = top_layers[2]["config"]
        seq1_layers = seq1_cfg["layers"]
        if len(seq1_layers) < 3 or seq1_layers[1].get("class_name") != "Functional":
            raise ValueError(f"Unexpected backbone block in {model_path}")

        backbone_cfg = seq1_layers[1]["config"]
        backbone = _build_functional_from_legacy_config(tf, backbone_cfg)

        input_shape = tuple(backbone.input_shape[1:])
        inputs = tf.keras.Input(shape=input_shape, name="input_image")
        x = backbone(inputs)

        for tail_entry in seq1_layers[2:]:
            tail_cls = getattr(tf.keras.layers, tail_entry["class_name"])
            x = tail_cls.from_config(dict(tail_entry["config"]))(x)

        head_layers: List[str] = []
        for head_entry in seq3_cfg["layers"]:
            if head_entry["class_name"] == "InputLayer":
                continue
            head_cfg = dict(head_entry["config"])
            head_cfg.pop("batch_input_shape", None)
            head_cls = getattr(tf.keras.layers, head_entry["class_name"])
            head_layer = head_cls.from_config(head_cfg)
            x = head_layer(x)
            head_layers.append(head_cfg["name"])

        model = tf.keras.Model(inputs=inputs, outputs=x, name="deepfake_detector")

        weights_root = h5_file["model_weights"]
        seq1_group = weights_root[seq1_cfg["name"]]
        seq3_group = weights_root[seq3_cfg["name"]]

        for layer in backbone.layers:
            if layer.weights and layer.name in seq1_group:
                _assign_layer_weights(layer, seq1_group[layer.name])

        for layer_name in head_layers:
            layer = model.get_layer(layer_name)
            if layer.weights:
                _assign_layer_weights(layer, seq3_group[layer_name])

    return model


def load_detector_model(
    model_path: Optional[Union[str, Path]] = None,
    *,
    use_cache: bool = True,
) -> Any:
    """Load and cache the Keras deepfake detection model."""
    resolved_path = Path(model_path).resolve() if model_path is not None else DEFAULT_MODEL_PATH.resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(f"Model file not found: {resolved_path}")
    if not resolved_path.is_file():
        raise ValueError(f"Model path is not a file: {resolved_path}")

    if use_cache:
        with _MODEL_LOCK:
            if resolved_path in _MODEL_CACHE:
                return _MODEL_CACHE[resolved_path]
            model = _load_model_uncached(resolved_path)
            _MODEL_CACHE[resolved_path] = model
            return model

    return _load_model_uncached(resolved_path)


def _load_model_uncached(resolved_path: Path) -> Any:

    tf = _import_tensorflow()

    class CompatDepthwiseConv2D(tf.keras.layers.DepthwiseConv2D):
        @classmethod
        def from_config(cls, config: Dict[str, Any]) -> Any:
            cleaned = dict(config)
            cleaned.pop("groups", None)
            return super().from_config(cleaned)

    try:
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Do not pass an `input_shape`/`input_dim` argument to a layer.*",
                category=UserWarning,
            )
            model = tf.keras.models.load_model(
                str(resolved_path),
                compile=False,
                custom_objects={"DepthwiseConv2D": CompatDepthwiseConv2D},
            )
    except (TypeError, ValueError):
        model = _load_legacy_teachable_machine_h5(tf, resolved_path)

    return model


def _resolve_target_size(model: Any) -> Tuple[int, int]:
    input_shape = getattr(model, "input_shape", None)
    if (
        isinstance(input_shape, tuple)
        and len(input_shape) >= 3
        and isinstance(input_shape[1], int)
        and isinstance(input_shape[2], int)
    ):
        return (input_shape[2], input_shape[1])
    return DEFAULT_TARGET_SIZE


def _extract_deepfake_score(raw_output: np.ndarray) -> float:
    """Extract P(deepfake) from either 2-class softmax [real, deepfake] or 1-unit sigmoid."""
    output = np.asarray(raw_output, dtype=np.float32)
    if output.ndim == 2 and output.shape[1] == 2:
        score = float(output[0, 1])
    elif output.size == 1:
        score = float(np.ravel(output)[0])
    else:
        raise ValueError(f"Unsupported model output shape: {output.shape}")
    return float(min(max(score, 0.0), 1.0))


def _validate_threshold(threshold: float) -> float:
    value = float(threshold)
    if not (0.0 <= value <= 1.0) or np.isnan(value):
        raise ValueError(f"threshold must be between 0.0 and 1.0, got {threshold!r}")
    return value


def predict_image(
    image_path: Union[str, Path],
    threshold: float = 0.5,
    model_path: Optional[Union[str, Path]] = None,
    model: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run deepfake detection on a single image file.

    Returns:
        Dictionary with keys ``label``, ``confidence``, ``raw_score``, and ``threshold``.
    """
    validated_threshold = _validate_threshold(threshold)
    detector = model if model is not None else load_detector_model(model_path)
    target_size = _resolve_target_size(detector)

    tensor = load_and_preprocess_image(image_path, target_size=target_size)
    raw_output = detector.predict(tensor, verbose=0)
    raw_score = _extract_deepfake_score(raw_output)

    is_deepfake = raw_score >= validated_threshold
    label = "DEEPFAKE" if is_deepfake else "REAL"
    confidence = raw_score if is_deepfake else (1.0 - raw_score)

    return {
        "label": label,
        "confidence": float(confidence),
        "raw_score": float(raw_score),
        "threshold": validated_threshold,
    }


def predict_directory(
    directory: Union[str, Path],
    threshold: float = 0.5,
    model_path: Optional[Union[str, Path]] = None,
    recursive: bool = False,
) -> List[Dict[str, Any]]:
    """Scan a directory of images and return per-file prediction records."""
    validated_threshold = _validate_threshold(threshold)
    dir_path = Path(directory)
    if not dir_path.exists():
        raise FileNotFoundError(f"Directory not found: {dir_path}")
    if not dir_path.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {dir_path}")

    iterator = dir_path.rglob("*") if recursive else dir_path.iterdir()
    image_files = sorted(
        p for p in iterator if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not image_files:
        raise ValueError(f"No supported image files found in: {dir_path}")

    detector = load_detector_model(model_path)
    results: List[Dict[str, Any]] = []
    for file_path in image_files:
        try:
            prediction = predict_image(
                file_path,
                threshold=validated_threshold,
                model=detector,
            )
            results.append({"image": str(file_path), **prediction})
        except Exception as exc:
            results.append({"image": str(file_path), "error": str(exc)})
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Classify images as REAL or DEEPFAKE using the TensorFlow/Keras detector.",
    )
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument(
        "--image",
        type=Path,
        help="Path to a single image file to analyze.",
    )
    target_group.add_argument(
        "--dir",
        type=Path,
        help="Path to a directory of images for batch scanning.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Deepfake probability threshold in [0.0, 1.0] (default: 0.5).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help=f"Optional path to a Keras model file (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="When used with --dir, scan subdirectories recursively.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.image is not None:
            result = predict_image(
                args.image,
                threshold=args.threshold,
                model_path=args.model,
            )
            if args.as_json:
                print(json.dumps(result, indent=2))
            else:
                print(
                    f"[{result['label']}] {args.image} | "
                    f"confidence={result['confidence']:.4f} ({result['confidence'] * 100:.2f}%) | "
                    f"raw_score={result['raw_score']:.4f} | threshold={result['threshold']:.2f}"
                )
            return 0

        results = predict_directory(
            args.dir,
            threshold=args.threshold,
            model_path=args.model,
            recursive=args.recursive,
        )
        has_errors = any("error" in item for item in results)
        if args.as_json:
            print(json.dumps({"directory": str(args.dir), "results": results}, indent=2))
        else:
            for item in results:
                if "error" in item:
                    print(f"[ERROR] {item['image']} | {item['error']}", file=sys.stderr)
                else:
                    print(
                        f"[{item['label']}] {item['image']} | "
                        f"confidence={item['confidence']:.4f} ({item['confidence'] * 100:.2f}%) | "
                        f"raw_score={item['raw_score']:.4f}"
                    )
        return 1 if has_errors else 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
