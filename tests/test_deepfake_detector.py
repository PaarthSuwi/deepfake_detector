"""Automated tests for preprocessing, model inference, CLI, and Tkinter GUI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tkinter as tk
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gui.app import DeepfakeApp
from predict import (
    DEFAULT_MODEL_PATH,
    load_detector_model,
    predict_directory,
    predict_image,
)
from utils.preprocessing import DEFAULT_TARGET_SIZE, load_and_preprocess_image

SAMPLE_IMAGE = REPO_ROOT / "image.png"


def _create_synthetic_image(
    path: Path,
    *,
    mode: str = "RGB",
    size: tuple[int, int] = (320, 240),
    seed: int = 42,
) -> Path:
    rng = np.random.default_rng(seed)
    channels = len(mode)
    if channels == 1:
        data = rng.integers(0, 256, size=(size[1], size[0]), dtype=np.uint8)
    else:
        data = rng.integers(0, 256, size=(size[1], size[0], channels), dtype=np.uint8)
    Image.fromarray(data, mode=mode).save(path)
    return path


class TestPreprocessing:
    def test_sample_image_preprocessing(self) -> None:
        tensor = load_and_preprocess_image(SAMPLE_IMAGE)
        assert tensor.shape == (1, *DEFAULT_TARGET_SIZE, 3)
        assert tensor.dtype == np.float32
        assert np.isfinite(tensor).all()
        assert float(tensor.min()) >= -1.0
        assert float(tensor.max()) <= 1.0

    @pytest.mark.parametrize("mode,ext", [("RGB", ".png"), ("RGBA", ".png"), ("L", ".jpg")])
    def test_synthetic_modes_produce_valid_tensor(
        self, tmp_path: Path, mode: str, ext: str
    ) -> None:
        img_path = _create_synthetic_image(tmp_path / f"sample_{mode}{ext}", mode=mode)
        tensor = load_and_preprocess_image(img_path)
        assert tensor.shape == (1, 224, 224, 3)
        assert tensor.dtype == np.float32
        assert float(tensor.min()) >= -1.0
        assert float(tensor.max()) <= 1.0

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_and_preprocess_image(tmp_path / "does_not_exist.png")

    def test_directory_path_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            load_and_preprocess_image(tmp_path)

    def test_corrupt_image_raises(self, tmp_path: Path) -> None:
        corrupt = tmp_path / "corrupt.png"
        corrupt.write_bytes(b"not-a-valid-png-header")
        with pytest.raises(ValueError):
            load_and_preprocess_image(corrupt)

    def test_invalid_target_size_raises(self) -> None:
        with pytest.raises(ValueError):
            load_and_preprocess_image(SAMPLE_IMAGE, target_size=(0, 224))


class TestModelInference:
    def test_model_loads_from_different_cwd(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        model = load_detector_model()
        assert DEFAULT_MODEL_PATH.exists()
        assert tuple(model.input_shape[1:]) == (224, 224, 3)
        assert tuple(model.output_shape[1:]) == (2,)

    def test_predict_sample_image(self) -> None:
        result = predict_image(SAMPLE_IMAGE)
        assert set(result.keys()) == {"label", "confidence", "raw_score", "threshold"}
        assert result["label"] == "DEEPFAKE"
        assert result["threshold"] == pytest.approx(0.5)
        assert 0.9 < result["raw_score"] <= 1.0
        assert result["confidence"] == pytest.approx(result["raw_score"])

    def test_threshold_controls_label_and_confidence(self) -> None:
        baseline = predict_image(SAMPLE_IMAGE, threshold=0.5)
        strict = predict_image(SAMPLE_IMAGE, threshold=1.0)
        assert strict["raw_score"] == pytest.approx(baseline["raw_score"])
        if baseline["raw_score"] < 1.0:
            assert strict["label"] == "REAL"
            assert strict["confidence"] == pytest.approx(1.0 - baseline["raw_score"])

    def test_deterministic_synthetic_fixture(self, tmp_path: Path) -> None:
        noise_img = _create_synthetic_image(tmp_path / "noise.png", seed=1234)
        solid_img = tmp_path / "solid.png"
        Image.new("RGB", (224, 224), color=(128, 128, 128)).save(solid_img)

        res1 = predict_image(noise_img)
        res2 = predict_image(noise_img)
        res_solid = predict_image(solid_img)

        assert res1 == res2
        for res in (res1, res_solid):
            assert res["label"] in {"REAL", "DEEPFAKE"}
            assert 0.0 <= res["raw_score"] <= 1.0
            assert 0.5 <= res["confidence"] <= 1.0

    @pytest.mark.parametrize("bad_threshold", [-0.01, 1.01, float("nan")])
    def test_invalid_threshold_raises(self, bad_threshold: float) -> None:
        with pytest.raises(ValueError):
            predict_image(SAMPLE_IMAGE, threshold=bad_threshold)

    def test_predict_directory_handles_valid_and_corrupt_files(self, tmp_path: Path) -> None:
        _create_synthetic_image(tmp_path / "a.png", seed=1)
        _create_synthetic_image(tmp_path / "b.jpg", seed=2)
        (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
        (tmp_path / "broken.png").write_bytes(b"corrupt")

        results = predict_directory(tmp_path)
        assert len(results) == 3
        by_name = {Path(item["image"]).name: item for item in results}
        assert by_name["a.png"]["label"] in {"REAL", "DEEPFAKE"}
        assert by_name["b.jpg"]["label"] in {"REAL", "DEEPFAKE"}
        assert "error" in by_name["broken.png"]

    def test_predict_directory_validation(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            predict_directory(tmp_path / "missing_dir")
        with pytest.raises(NotADirectoryError):
            predict_directory(SAMPLE_IMAGE)
        with pytest.raises(ValueError):
            predict_directory(tmp_path)


class TestCLI:
    def _run_cli(self, args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["TF_CPP_MIN_LOG_LEVEL"] = "2"
        return subprocess.run(
            [sys.executable, str(REPO_ROOT / "predict.py"), *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )

    def test_cli_single_image_json_from_other_cwd(self, tmp_path: Path) -> None:
        proc = self._run_cli(["--image", str(SAMPLE_IMAGE), "--json"], cwd=tmp_path)
        assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout)
        assert set(payload.keys()) == {"label", "confidence", "raw_score", "threshold"}
        assert payload["label"] == "DEEPFAKE"
        assert payload["raw_score"] > 0.9

    def test_cli_batch_directory_json(self, tmp_path: Path) -> None:
        batch_dir = tmp_path / "images"
        batch_dir.mkdir()
        _create_synthetic_image(batch_dir / "one.png", seed=10)
        _create_synthetic_image(batch_dir / "two.png", seed=20)

        proc = self._run_cli(["--dir", str(batch_dir), "--json"], cwd=tmp_path)
        assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout)
        assert len(payload["results"]) == 2
        assert all("label" in item for item in payload["results"])

    def test_cli_nonexistent_image_exits_nonzero(self, tmp_path: Path) -> None:
        proc = self._run_cli(["--image", str(tmp_path / "missing.png")], cwd=tmp_path)
        assert proc.returncode != 0
        assert "Error:" in proc.stderr


class TestGUI:
    def test_gui_instantiation_and_state_updates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError as exc:
            pytest.skip(f"Tkinter display unavailable in this environment: {exc}")

        try:
            app = DeepfakeApp(root, preload_model=False)
            assert app.verdict_badge.cget("text") == "READY"

            app._apply_result(
                {
                    "label": "DEEPFAKE",
                    "confidence": 0.98,
                    "raw_score": 0.98,
                    "threshold": 0.5,
                }
            )
            assert app.verdict_badge.cget("text") == "DEEPFAKE DETECTED"
            assert "98.00%" in app.result_details.cget("text")

            app._apply_result(
                {
                    "label": "REAL",
                    "confidence": 0.92,
                    "raw_score": 0.08,
                    "threshold": 0.5,
                }
            )
            assert app.verdict_badge.cget("text") == "REAL IMAGE"
            assert "92.00%" in app.result_details.cget("text")

            app._render_preview(SAMPLE_IMAGE)
            assert app._photo_image is not None

            # Verify live slider re-evaluation and safe close during active state.
            app._last_raw_score = 0.75
            app.threshold_var.set(0.90)
            app._on_threshold_change("0.90")
            assert app.verdict_badge.cget("text") == "REAL IMAGE"
            app.close()
            assert app._closing.is_set()
        finally:
            try:
                root.destroy()
            except tk.TclError:
                pass


class TestRegressionFixes:
    def test_16bit_png_scales_instead_of_clamping(self, tmp_path: Path) -> None:
        gradient = np.linspace(0, 65535, 224 * 224, dtype=np.uint16).reshape((224, 224))
        path = tmp_path / "grad16.png"
        Image.fromarray(gradient).save(path)

        tensor = load_and_preprocess_image(path)
        assert float(tensor.min()) < -0.95
        assert float(tensor.max()) > 0.95
        # Verify pixels aren't all saturated near +1.0 (only the bright half > 0.5).
        assert float((tensor > 0.95).mean()) < 0.15

    def test_rgba_transparent_pixels_composite_onto_white(self, tmp_path: Path) -> None:
        arr = np.zeros((32, 32, 4), dtype=np.uint8)
        arr[:, :, 0] = 255  # hidden red behind alpha=0
        arr[:, :, 3] = 0
        path = tmp_path / "hidden_rgba.png"
        Image.fromarray(arr, mode="RGBA").save(path)

        tensor = load_and_preprocess_image(path)
        assert np.allclose(tensor[0, 0, 0], [1.0, 1.0, 1.0], atol=1e-4)

    def test_decompression_bomb_wraps_as_value_error(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        path = tmp_path / "tiny.png"
        Image.new("RGB", (10, 10), (10, 20, 30)).save(path)
        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 40)
        with pytest.raises(ValueError, match="Could not decode image"):
            load_and_preprocess_image(path)

    def test_concurrent_model_load_uses_lock(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import concurrent.futures
        import time
        import predict

        calls = 0

        def fake_loader(path: Path) -> str:
            nonlocal calls
            calls += 1
            time.sleep(0.05)
            return f"loaded:{path.name}"

        monkeypatch.setattr(predict, "_MODEL_CACHE", {})
        monkeypatch.setattr(predict, "_load_model_uncached", fake_loader)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: predict.load_detector_model(), range(4)))

        assert calls == 1
        assert len(set(results)) == 1

    def test_gui_worker_queue_completes_without_tcl_deadlock(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import time
        import tkinter as tk
        import gui.app as gui_app

        img_path = tmp_path / "gui_sample.png"
        Image.new("RGB", (64, 64), (20, 40, 60)).save(img_path)

        monkeypatch.setattr(gui_app, "load_detector_model", lambda *a, **k: object())
        monkeypatch.setattr(
            gui_app,
            "predict_image",
            lambda p, threshold=0.5: {
                "label": "DEEPFAKE" if 0.85 >= threshold else "REAL",
                "confidence": 0.85 if 0.85 >= threshold else 0.15,
                "raw_score": 0.85,
                "threshold": threshold,
            },
        )

        root = tk.Tk()
        root.withdraw()
        app = gui_app.DeepfakeApp(root, preload_model=True)
        app.analyze_image(img_path)

        deadline = time.time() + 5.0
        while (app._last_raw_score is None or app._busy) and time.time() < deadline:
            root.update()
            time.sleep(0.02)

        assert app._busy is False
        assert app._last_raw_score == pytest.approx(0.85)
        assert app.verdict_badge.cget("text") == "DEEPFAKE DETECTED"
        app.threshold_var.set(0.90)
        app._on_threshold_change("0.90")
        assert app.verdict_badge.cget("text") == "REAL IMAGE"
        app.close()
