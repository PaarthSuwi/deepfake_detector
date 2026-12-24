"""Tkinter desktop GUI for interactive deepfake image screening."""

from __future__ import annotations

import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image, ImageOps, ImageTk

from predict import load_detector_model, predict_image

PREVIEW_SIZE = (300, 300)
FILE_TYPES = [
    ("Image files", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"),
    ("All files", "*.*"),
]


class DeepfakeApp:
    """Tkinter GUI wrapping the TensorFlow deepfake detector with async inference."""

    def __init__(self, root: tk.Tk, *, preload_model: bool = True) -> None:
        self.root = root
        self.root.title("Deepfake Detector")
        self.root.geometry("540x680")
        self.root.minsize(480, 600)
        self.root.configure(bg="#0f172a")

        self._photo_image: Optional[ImageTk.PhotoImage] = None
        self._busy = False
        self._current_image_path: Optional[Path] = None
        self.threshold_var = tk.DoubleVar(value=0.50)

        self._build_ui()
        if preload_model:
            self._start_model_preload()

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Confidence.Horizontal.TProgressbar", thickness=14)

        header = tk.Frame(self.root, bg="#0f172a", pady=14)
        header.pack(fill=tk.X, padx=20)

        tk.Label(
            header,
            text="Deepfake Image Detector",
            font=("Segoe UI", 18, "bold"),
            fg="#f8fafc",
            bg="#0f172a",
        ).pack()
        tk.Label(
            header,
            text="MobileNetV2 Screening Tool (Not Forensic Proof)",
            font=("Segoe UI", 9),
            fg="#94a3b8",
            bg="#0f172a",
        ).pack(pady=(2, 0))

        preview_frame = tk.Frame(
            self.root,
            width=320,
            height=320,
            bg="#1e293b",
            highlightbackground="#334155",
            highlightthickness=1,
        )
        preview_frame.pack(pady=(4, 12))
        preview_frame.pack_propagate(False)

        self.preview_label = tk.Label(
            preview_frame,
            text="No image selected\n\nClick 'Browse Image' to analyze a file",
            font=("Segoe UI", 10),
            fg="#94a3b8",
            bg="#1e293b",
            justify=tk.CENTER,
        )
        self.preview_label.pack(expand=True, fill=tk.BOTH)

        controls = tk.Frame(self.root, bg="#0f172a")
        controls.pack(fill=tk.X, padx=24, pady=4)

        self.browse_button = tk.Button(
            controls,
            text="Browse Image",
            command=self.browse_image,
            font=("Segoe UI", 11, "bold"),
            bg="#2563eb",
            fg="#ffffff",
            activebackground="#1d4ed8",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            padx=18,
            pady=8,
            cursor="hand2",
        )
        self.browse_button.pack(pady=(0, 10))

        threshold_row = tk.Frame(controls, bg="#0f172a")
        threshold_row.pack(fill=tk.X)

        self.threshold_title = tk.Label(
            threshold_row,
            text="Decision Threshold: 0.50",
            font=("Segoe UI", 10),
            fg="#cbd5e1",
            bg="#0f172a",
        )
        self.threshold_title.pack(side=tk.LEFT)

        self.threshold_scale = tk.Scale(
            controls,
            from_=0.10,
            to=0.90,
            resolution=0.05,
            orient=tk.HORIZONTAL,
            variable=self.threshold_var,
            command=self._on_threshold_change,
            bg="#0f172a",
            fg="#e2e8f0",
            troughcolor="#1e293b",
            highlightthickness=0,
            showvalue=False,
        )
        self.threshold_scale.pack(fill=tk.X, pady=(2, 8))

        result_card = tk.Frame(
            self.root,
            bg="#1e293b",
            highlightbackground="#334155",
            highlightthickness=1,
            padx=16,
            pady=14,
        )
        result_card.pack(fill=tk.X, padx=24, pady=6)

        self.verdict_badge = tk.Label(
            result_card,
            text="READY",
            font=("Segoe UI", 12, "bold"),
            fg="#e2e8f0",
            bg="#334155",
            padx=14,
            pady=5,
        )
        self.verdict_badge.pack()

        self.confidence_bar = ttk.Progressbar(
            result_card,
            style="Confidence.Horizontal.TProgressbar",
            orient=tk.HORIZONTAL,
            mode="determinate",
            maximum=100,
            value=0,
        )
        self.confidence_bar.pack(fill=tk.X, pady=(12, 8))

        self.result_details = tk.Label(
            result_card,
            text="Select an image to run inference.",
            font=("Segoe UI", 10),
            fg="#cbd5e1",
            bg="#1e293b",
            justify=tk.CENTER,
        )
        self.result_details.pack()

        self.status_var = tk.StringVar(value="Idle")
        status_bar = tk.Label(
            self.root,
            textvariable=self.status_var,
            font=("Segoe UI", 9),
            fg="#94a3b8",
            bg="#0f172a",
            anchor=tk.W,
            padx=16,
            pady=6,
        )
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _on_threshold_change(self, _value: str) -> None:
        threshold = float(self.threshold_var.get())
        self.threshold_title.config(text=f"Decision Threshold: {threshold:.2f}")

    def _start_model_preload(self) -> None:
        self.status_var.set("Loading TensorFlow model in background...")

        def _worker() -> None:
            try:
                load_detector_model()
                self._schedule_ui(lambda: self.status_var.set("Model ready."))
            except Exception as exc:
                self._schedule_ui(lambda err=exc: self._handle_error("Model Load Error", err))

        threading.Thread(target=_worker, daemon=True).start()

    def _schedule_ui(self, callback: Any) -> None:
        try:
            if self.root.winfo_exists():
                self.root.after(0, callback)
        except tk.TclError:
            pass

    def browse_image(self) -> None:
        if self._busy:
            return
        file_path = filedialog.askopenfilename(
            title="Select Image to Analyze",
            filetypes=FILE_TYPES,
        )
        if file_path:
            self.analyze_image(Path(file_path))

    def _render_preview(self, image_path: Path) -> None:
        with Image.open(image_path) as img:
            img.load()
            oriented = ImageOps.exif_transpose(img).convert("RGB")
            oriented.thumbnail(PREVIEW_SIZE, Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(oriented)

        self._photo_image = photo
        self.preview_label.configure(image=photo, text="")

    def analyze_image(self, image_path: Path) -> None:
        """Render the image preview and run model inference on a worker thread."""
        try:
            self._render_preview(image_path)
        except Exception as exc:
            self._handle_error("Invalid Image", exc)
            return

        self._current_image_path = image_path
        self._set_busy(True, f"Analyzing {image_path.name}...")
        threshold = float(self.threshold_var.get())

        def _worker() -> None:
            try:
                result = predict_image(image_path, threshold=threshold)
                self._schedule_ui(lambda res=result: self._apply_result(res))
            except Exception as exc:
                self._schedule_ui(lambda err=exc: self._handle_error("Prediction Error", err))
            finally:
                self._schedule_ui(lambda: self._set_busy(False))

        threading.Thread(target=_worker, daemon=True).start()

    def _set_busy(self, busy: bool, status_text: Optional[str] = None) -> None:
        self._busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.browse_button.config(state=state)
        if busy:
            self.verdict_badge.config(text="ANALYZING...", bg="#475569", fg="#f8fafc")
            self.confidence_bar["value"] = 0
        if status_text is not None:
            self.status_var.set(status_text)

    def _apply_result(self, result: Dict[str, Any]) -> None:
        label = result["label"]
        confidence = float(result["confidence"])
        raw_score = float(result["raw_score"])
        threshold = float(result["threshold"])

        if label == "DEEPFAKE":
            self.verdict_badge.config(text="DEEPFAKE DETECTED", bg="#dc2626", fg="#ffffff")
        else:
            self.verdict_badge.config(text="REAL IMAGE", bg="#16a34a", fg="#ffffff")

        self.confidence_bar["value"] = round(confidence * 100, 2)
        self.result_details.config(
            text=(
                f"Confidence: {confidence * 100:.2f}%\n"
                f"Raw Deepfake Score: {raw_score:.4f}  |  Threshold: {threshold:.2f}"
            )
        )
        if self._current_image_path is not None:
            self.status_var.set(f"Completed: {self._current_image_path.name} -> {label}")

    def _handle_error(self, title: str, exc: Exception) -> None:
        self.verdict_badge.config(text="ERROR", bg="#b45309", fg="#ffffff")
        self.confidence_bar["value"] = 0
        self.result_details.config(text=str(exc))
        self.status_var.set(f"{title}: {exc}")
        try:
            if self.root.winfo_exists():
                messagebox.showerror(title, str(exc))
        except tk.TclError:
            pass


def main() -> None:
    root = tk.Tk()
    DeepfakeApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
