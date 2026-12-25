"""Tkinter desktop GUI for interactive deepfake image screening."""

from __future__ import annotations

import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image, ImageTk

from predict import load_detector_model, predict_image
from utils.preprocessing import normalize_pil_to_rgb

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
        self._closing = threading.Event()
        self._ui_queue: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._poll_after_id: Optional[str] = None
        self._current_image_path: Optional[Path] = None
        self._last_raw_score: Optional[float] = None
        self.threshold_var = tk.DoubleVar(value=0.50)

        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._build_ui()
        self._poll_after_id = self.root.after(25, self._drain_ui_queue)
        if preload_model:
            self._start_model_preload()

    def close(self) -> None:
        """Signal background threads to stop scheduling UI callbacks and close cleanly."""
        self._closing.set()
        if self._poll_after_id is not None:
            try:
                self.root.after_cancel(self._poll_after_id)
            except (tk.TclError, RuntimeError):
                pass
            self._poll_after_id = None
        try:
            self.root.destroy()
        except (tk.TclError, RuntimeError):
            pass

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
            wraplength=440,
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
        if not self._busy and self._last_raw_score is not None:
            raw_score = self._last_raw_score
            is_deepfake = raw_score >= threshold
            label = "DEEPFAKE" if is_deepfake else "REAL"
            confidence = raw_score if is_deepfake else (1.0 - raw_score)
            self._apply_result(
                {
                    "label": label,
                    "confidence": float(confidence),
                    "raw_score": raw_score,
                    "threshold": threshold,
                }
            )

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
        """Queue a callback from any background thread for main-thread execution."""
        if self._closing.is_set():
            return
        self._ui_queue.put(callback)

    def _drain_ui_queue(self) -> None:
        """Drain queued worker callbacks safely on the Tkinter main thread."""
        if self._closing.is_set():
            return
        try:
            if not self.root.winfo_exists():
                return
            while True:
                callback = self._ui_queue.get_nowait()
                if self._closing.is_set():
                    return
                try:
                    callback()
                except (tk.TclError, RuntimeError):
                    pass
        except queue.Empty:
            pass
        except (tk.TclError, RuntimeError):
            return

        if not self._closing.is_set():
            try:
                self._poll_after_id = self.root.after(25, self._drain_ui_queue)
            except (tk.TclError, RuntimeError):
                self._poll_after_id = None

    def browse_image(self) -> None:
        if self._busy:
            return
        file_path = filedialog.askopenfilename(
            title="Select Image to Analyze",
            filetypes=FILE_TYPES,
        )
        if file_path:
            self.analyze_image(Path(file_path))

    def _clear_preview(self, message: str = "No image selected\n\nClick 'Browse Image' to analyze a file") -> None:
        self._photo_image = None
        try:
            self.preview_label.configure(image="", text=message)
        except (tk.TclError, RuntimeError):
            pass

    def _render_preview(self, image_path: Path) -> None:
        with Image.open(image_path) as img:
            img.load()
            oriented = normalize_pil_to_rgb(img)
            oriented.thumbnail(PREVIEW_SIZE, Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(oriented)

        self._photo_image = photo
        self.preview_label.configure(image=photo, text="")

    def analyze_image(self, image_path: Path) -> None:
        """Render the image preview and run model inference on a worker thread."""
        if self._busy or self._closing.is_set():
            return

        try:
            self._render_preview(image_path)
        except Exception as exc:
            self._current_image_path = None
            self._last_raw_score = None
            self._clear_preview("Invalid or unreadable image")
            self._handle_error("Invalid Image", exc)
            return

        initial_threshold = float(self.threshold_var.get())
        self._current_image_path = image_path
        self._last_raw_score = None
        self._set_busy(True, f"Analyzing {image_path.name}...")

        def _worker() -> None:
            try:
                result = predict_image(image_path, threshold=initial_threshold)
                # Re-evaluate against the latest slider value on the UI thread in case it moved mid-inference.
                def _apply_latest(raw: float = float(result["raw_score"])) -> None:
                    live_threshold = float(self.threshold_var.get())
                    is_df = raw >= live_threshold
                    self._apply_result(
                        {
                            "label": "DEEPFAKE" if is_df else "REAL",
                            "confidence": raw if is_df else (1.0 - raw),
                            "raw_score": raw,
                            "threshold": live_threshold,
                        }
                    )

                self._schedule_ui(_apply_latest)
            except Exception as exc:
                self._schedule_ui(lambda err=exc: self._handle_error("Prediction Error", err))
            finally:
                self._schedule_ui(lambda: self._set_busy(False))

        threading.Thread(target=_worker, daemon=True).start()

    def _set_busy(self, busy: bool, status_text: Optional[str] = None) -> None:
        self._busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        try:
            self.browse_button.config(state=state)
            if busy:
                self.verdict_badge.config(text="ANALYZING...", bg="#475569", fg="#f8fafc")
                self.confidence_bar["value"] = 0
            if status_text is not None:
                self.status_var.set(status_text)
        except (tk.TclError, RuntimeError):
            pass

    def _apply_result(self, result: Dict[str, Any]) -> None:
        label = result["label"]
        confidence = float(result["confidence"])
        raw_score = float(result["raw_score"])
        threshold = float(result["threshold"])
        self._last_raw_score = raw_score

        try:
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
        except (tk.TclError, RuntimeError):
            pass

    def _handle_error(self, title: str, exc: Exception) -> None:
        try:
            self.verdict_badge.config(text="ERROR", bg="#b45309", fg="#ffffff")
            self.confidence_bar["value"] = 0
            self.result_details.config(text=str(exc))
            self.status_var.set(f"{title}: {exc}")
            if self.root.winfo_exists():
                messagebox.showerror(title, str(exc))
        except (tk.TclError, RuntimeError):
            pass


def main() -> None:
    root = tk.Tk()
    DeepfakeApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
