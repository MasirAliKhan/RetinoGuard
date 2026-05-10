"""Enhanced GUI for RetCLIP inference."""

import glob
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import torch
from PIL import Image, ImageTk

from inference import RetCLIPInference


class RetCLIPGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("RetCLIP Inference Studio")
        self.geometry("1120x760")
        self.minsize(980, 680)

        # Internal state
        self.checkpoints = self._find_checkpoints()
        self.selected_checkpoint = tk.StringVar()
        self.image_path = tk.StringVar()
        self.device_str = tk.StringVar(value="cuda" if torch.cuda.is_available() else "cpu")
        self.status_text = tk.StringVar(value="Ready")
        self.result_text = tk.StringVar(value="Prediction: -")
        self.confidence_text = tk.StringVar(value="Confidence: -")
        self.image_preview = None

        self.class_order = ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]
        self.class_colors = {
            "No DR": "#16a34a",
            "Mild DR": "#65a30d",
            "Moderate DR": "#f59e0b",
            "Severe DR": "#f97316",
            "Proliferative DR": "#dc2626",
        }

        if self.checkpoints:
            self.selected_checkpoint.set(self.checkpoints[-1])

        self._setup_styles()
        self._build_widgets()

    def _setup_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")

        dark_bg = "#0b1220"
        card_bg = "#111827"
        border = "#334155"
        label_fg = "#e5e7eb"
        muted_fg = "#9ca3af"
        primary_fg = "#f8fafc"

        style.configure("Card.TLabelframe", background=card_bg, bordercolor=border)
        style.configure("Card.TLabelframe.Label", background=card_bg, foreground=muted_fg)
        style.configure("Title.TLabel", background=dark_bg, foreground=primary_fg, font=("Segoe UI", 18, "bold"))
        style.configure("Subtitle.TLabel", background=dark_bg, foreground=muted_fg, font=("Segoe UI", 10))
        style.configure(
            "Primary.TButton",
            font=("Segoe UI", 10, "bold"),
            background="#1f2937",
            foreground=label_fg,
        )
        style.map(
            "Primary.TButton",
            background=[("active", "#334155"), ("pressed", "#0f172a")],
            foreground=[("active", label_fg), ("pressed", label_fg)],
        )
        style.configure("Status.TLabel", background=card_bg, foreground=label_fg, font=("Segoe UI", 10))
        style.configure("Result.TLabel", background=card_bg, foreground=primary_fg, font=("Segoe UI", 13, "bold"))
        style.configure("Info.TLabel", background=card_bg, foreground=label_fg, font=("Segoe UI", 10))

        # Global widget colors for ttk widgets (varies a bit by OS theme)
        style.configure("TLabel", background=dark_bg, foreground=label_fg)
        style.configure("TFrame", background=dark_bg)
        style.configure("TEntry", fieldbackground="#0f172a", background="#0f172a", foreground=label_fg, bordercolor=border)
        style.configure("TCombobox", fieldbackground="#0f172a", background="#0f172a", foreground=label_fg)
        style.configure("TButton", background="#1f2937", foreground=label_fg)
        style.map(
            "TButton",
            background=[("active", "#334155"), ("pressed", "#0f172a")],
        )

        self.configure(bg=dark_bg)

    def _find_checkpoints(self):
        base_dir = os.path.join(os.getcwd(), "outputs")
        pattern = os.path.join(base_dir, "retclip_train_*", "best_model.pt")
        paths = glob.glob(pattern)
        paths.sort()
        return paths

    def _log(self, message):
        self.output_text.configure(state="normal")
        self.output_text.insert(tk.END, message + "\n")
        self.output_text.see(tk.END)
        self.output_text.configure(state="disabled")

    def _set_status(self, message):
        self.status_text.set(message)

    def _build_widgets(self):
        root = ttk.Frame(self, padding=14)
        root.pack(fill=tk.BOTH, expand=True)

        # Header
        header = ttk.Frame(root)
        header.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(header, text="RetCLIP Inference Studio", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="Select a checkpoint and image to visualize class probabilities",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 0))

        # Controls card
        controls = ttk.LabelFrame(root, text="Setup", style="Card.TLabelframe", padding=10)
        controls.pack(fill=tk.X, pady=(0, 8))
        controls.columnconfigure(1, weight=1)

        ttk.Label(controls, text="Checkpoint").grid(row=0, column=0, sticky="w", padx=(2, 8), pady=5)
        if self.checkpoints:
            self.model_combo = ttk.Combobox(
                controls,
                textvariable=self.selected_checkpoint,
                values=self.checkpoints,
                state="readonly",
            )
            self.model_combo.grid(row=0, column=1, sticky="ew", pady=5)
        else:
            ttk.Label(
                controls,
                text="No checkpoints found in outputs/retclip_train_*/best_model.pt",
                foreground="#b42318",
            ).grid(row=0, column=1, sticky="w", pady=5)

        ttk.Label(controls, text="Device").grid(row=1, column=0, sticky="w", padx=(2, 8), pady=5)
        self.device_entry = ttk.Entry(controls, textvariable=self.device_str, width=12)
        self.device_entry.grid(row=1, column=1, sticky="w", pady=5)

        ttk.Label(controls, text="Input image").grid(row=2, column=0, sticky="w", padx=(2, 8), pady=5)
        image_row = ttk.Frame(controls)
        image_row.grid(row=2, column=1, sticky="ew", pady=5)
        image_row.columnconfigure(0, weight=1)
        self.image_entry = ttk.Entry(image_row, textvariable=self.image_path)
        self.image_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ttk.Button(image_row, text="Browse Image", command=self._browse_image).grid(row=0, column=1, sticky="e")

        action_row = ttk.Frame(controls)
        action_row.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(8, 2))
        self.run_button = ttk.Button(
            action_row,
            text="Run Inference",
            style="Primary.TButton",
            command=self._run_inference_threaded,
        )
        self.run_button.pack(side=tk.LEFT)
        ttk.Label(action_row, textvariable=self.status_text, style="Status.TLabel").pack(side=tk.LEFT, padx=12)

        # Main content split
        content = ttk.Frame(root)
        content.pack(fill=tk.BOTH, expand=True)
        content.columnconfigure(0, weight=2)
        content.columnconfigure(1, weight=3)
        content.rowconfigure(0, weight=1)

        # Left card: preview
        preview_card = ttk.LabelFrame(content, text="Image Preview", style="Card.TLabelframe", padding=8)
        preview_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        preview_card.rowconfigure(1, weight=1)
        preview_card.columnconfigure(0, weight=1)
        ttk.Label(preview_card, text="Selected image", style="Info.TLabel").grid(row=0, column=0, sticky="w", padx=4, pady=(0, 6))

        self.preview_label = tk.Label(
            preview_card,
            text="No image selected",
            anchor="center",
            bg="#0f172a",
            fg="#d1d5db",
            relief="solid",
            bd=1,
        )
        self.preview_label.grid(row=1, column=0, sticky="nsew")

        # Right card: results
        results_card = ttk.LabelFrame(content, text="Prediction Results", style="Card.TLabelframe", padding=10)
        results_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        results_card.columnconfigure(0, weight=1)

        summary = ttk.Frame(results_card)
        summary.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        summary.columnconfigure(0, weight=1)
        ttk.Label(summary, textvariable=self.result_text, style="Result.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(summary, textvariable=self.confidence_text, style="Info.TLabel").grid(row=1, column=0, sticky="w", pady=(3, 0))

        self.prob_container = ttk.Frame(results_card)
        self.prob_container.grid(row=1, column=0, sticky="nsew")
        self.prob_container.columnconfigure(1, weight=1)

        self.prob_canvases = {}
        self.prob_value_labels = {}
        for idx, class_name in enumerate(self.class_order):
            ttk.Label(self.prob_container, text=class_name, width=16).grid(row=idx, column=0, sticky="w", pady=8, padx=(0, 8))
            canvas = tk.Canvas(self.prob_container, height=18, bg="#1f2937", highlightthickness=0)
            canvas.grid(row=idx, column=1, sticky="ew", pady=8, padx=(0, 8))
            canvas.create_rectangle(0, 0, 0, 18, fill=self.class_colors[class_name], width=0, tags="fill")
            value = ttk.Label(self.prob_container, text="0.00%", width=8)
            value.grid(row=idx, column=2, sticky="e", pady=8)

            self.prob_canvases[class_name] = canvas
            self.prob_value_labels[class_name] = value

        # Logs card
        logs_card = ttk.LabelFrame(root, text="Logs", style="Card.TLabelframe", padding=6)
        logs_card.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        self.output_text = tk.Text(
            logs_card,
            wrap="word",
            state="disabled",
            height=8,
            bg="#0f172a",
            fg="#e5e7eb",
            insertbackground="#e5e7eb",
            relief="solid",
            bd=1,
        )
        self.output_text.pack(fill=tk.BOTH, expand=True)

    def _clear_probability_display(self):
        for class_name in self.class_order:
            self._set_probability_bar(class_name, 0.0)

    def _set_probability_bar(self, class_name, prob_pct):
        canvas = self.prob_canvases[class_name]
        width = canvas.winfo_width()
        if width <= 1:
            width = 420
        fill_width = max(0, min(width, (prob_pct / 100.0) * width))
        canvas.coords("fill", 0, 0, fill_width, 18)
        self.prob_value_labels[class_name].config(text=f"{prob_pct:.2f}%")

    def _browse_image(self):
        filetypes = [("Image files", "*.png;*.jpg;*.jpeg;*.bmp;*.tiff;*.tif"), ("All files", "*.*")]
        filename = filedialog.askopenfilename(title="Select image", filetypes=filetypes)
        if filename:
            self.image_path.set(filename)
            self._update_image_preview(filename)

    def _update_image_preview(self, image_path):
        try:
            image = Image.open(image_path).convert("RGB")
            image.thumbnail((430, 430))
            self.image_preview = ImageTk.PhotoImage(image)
            self.preview_label.configure(image=self.image_preview, text="")
        except Exception:
            self.preview_label.configure(image="", text="Unable to preview selected image")
            self.image_preview = None

    def _run_inference_threaded(self):
        thread = threading.Thread(target=self._run_inference_worker, daemon=True)
        thread.start()

    def _run_inference_worker(self):
        checkpoint = self.selected_checkpoint.get()
        image_path = self.image_path.get()
        device_str = self.device_str.get().strip() or ("cuda" if torch.cuda.is_available() else "cpu")

        if not checkpoint:
            self.after(0, lambda: messagebox.showerror("Error", "No checkpoint selected."))
            return
        if not os.path.isfile(checkpoint):
            self.after(0, lambda: messagebox.showerror("Error", f"Checkpoint file not found:\n{checkpoint}"))
            return
        if not image_path:
            self.after(0, lambda: messagebox.showerror("Error", "Please select an input image."))
            return
        if not os.path.isfile(image_path):
            self.after(0, lambda: messagebox.showerror("Error", f"Image file not found:\n{image_path}"))
            return

        self.after(0, self._before_run_ui, checkpoint, image_path, device_str)
        try:
            inference = RetCLIPInference(checkpoint_path=checkpoint, device=device_str)
            result = inference.predict_image(image_path)
            if "error" in result:
                self.after(0, self._handle_inference_error, result["error"])
            else:
                self.after(0, self._update_result_ui, result)
        except Exception as e:
            self.after(0, self._handle_inference_error, str(e))
        finally:
            self.after(0, self._after_run_ui)

    def _before_run_ui(self, checkpoint, image_path, device_str):
        self.run_button.config(state=tk.DISABLED)
        self._set_status("Running inference...")
        self.result_text.set("Prediction: -")
        self.confidence_text.set("Confidence: -")
        self._clear_probability_display()
        self._update_image_preview(image_path)
        self._log("=" * 66)
        self._log(f"Checkpoint: {checkpoint}")
        self._log(f"Image: {image_path}")
        self._log(f"Device: {device_str}")

    def _after_run_ui(self):
        self.run_button.config(state=tk.NORMAL)
        self._set_status("Ready")

    def _handle_inference_error(self, err_msg):
        self._log(f"Error: {err_msg}")
        messagebox.showerror("Inference Error", err_msg)

    def _update_result_ui(self, result):
        predicted_label = result.get("predicted_label", "-")
        confidence = result.get("confidence")
        all_probs = result.get("all_probabilities", {})

        self.result_text.set(f"Prediction: {predicted_label}")
        if confidence is None:
            self.confidence_text.set("Confidence: -")
        else:
            self.confidence_text.set(f"Confidence: {confidence * 100:.2f}%")

        self._log(f"Predicted label: {predicted_label}")
        self._log(self.confidence_text.get())
        self._log("Class probabilities:")

        sorted_probs = sorted(((k, float(v)) for k, v in all_probs.items()), key=lambda x: x[1], reverse=True)
        for class_name in self.class_order:
            prob_pct = float(all_probs.get(class_name, 0.0)) * 100.0
            self._set_probability_bar(class_name, prob_pct)
            self._log(f"  {class_name}: {prob_pct:.2f}%")

        if sorted_probs:
            runner_up_name, runner_up_prob = sorted_probs[1] if len(sorted_probs) > 1 else ("-", 0.0)
            self._log(f"Runner-up: {runner_up_name} ({runner_up_prob * 100:.2f}%)")


def main():
    app = RetCLIPGUI()
    app.mainloop()


if __name__ == "__main__":
    main()

