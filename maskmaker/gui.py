"""Simple tkinter GUI: pick an image, see cutouts, save them.

Designed for non-technical users: one big button, one result grid, one save folder.
"""
from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from .export import export_all
from .pipeline import segment


class MaskMakerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Mask Maker — cut objects out of photos")
        root.geometry("900x640")

        self.image_path: str | None = None
        self.detections = []
        self.pil_images: dict[str, Image.Image] = {}
        self._photo = None  # keep tkinter ref alive

        top = ttk.Frame(root, padding=10)
        top.pack(fill="x")
        self.pick_btn = ttk.Button(top, text="📷  Choose a photo…", command=self.pick_image)
        self.pick_btn.pack(side="left")
        self.mode = tk.StringVar(value="Auto")
        modes = ["Auto", "Photo", "Drawing"]
        mode_box = ttk.Combobox(top, textvariable=self.mode, values=modes,
                                state="readonly", width=8)
        mode_box.pack(side="left", padx=(15, 0))
        ttk.Label(top, text="(Auto: photo or drawing)", font=("", 8)).pack(side="left", padx=(4, 0))
        self.status = ttk.Label(top, text="Pick a photo to start.", font=("", 11))
        self.status.pack(side="left", padx=15)

        self.canvas = tk.Canvas(root, bg="#2b2b2b", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=10)

        bottom = ttk.Frame(root, padding=10)
        bottom.pack(fill="x")
        self.save_btn = ttk.Button(bottom, text="💾  Save cutouts…", command=self.save_cutouts, state="disabled")
        self.save_btn.pack(side="left")
        hint = ttk.Label(bottom, text="Saves transparent PNGs + black/white mattes to a folder.", font=("", 9))
        hint.pack(side="left", padx=10)

    # --- actions ---------------------------------------------------------
    def pick_image(self):
        path = filedialog.askopenfilename(
            title="Choose a photo",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp"), ("All files", "*.*")],
        )
        if not path:
            return
        self.image_path = path
        self.status.config(text=f"Processing {Path(path).name}… (first run downloads models, be patient)")
        self.pick_btn.config(state="disabled")
        threading.Thread(target=self._process, args=(path,), daemon=True).start()

    def _process(self, path: str):
        try:
            mode = {"Auto": "auto", "Photo": "photo", "Drawing": "drawing"}[self.mode.get()]
            img, dets = segment(path, mode=mode)
            self.root.after(0, self._show_results, img, dets)
        except Exception as e:  # noqa: BLE001
            self.root.after(0, lambda: self.status.config(text="Something went wrong."))
            messagebox.showerror("Mask Maker", f"Could not process the image:\n{e}")

    def _show_results(self, img: Image.Image, dets):
        self.pick_btn.config(state="normal")
        self.detections = dets
        if not dets:
            self.status.config(text="Nothing detected — try another photo.")
            return
        from .pipeline import overlay_preview

        preview = overlay_preview(img, dets)
        preview.thumbnail((860, 460))
        self.pil_images["preview"] = preview
        self._photo = ImageTk.PhotoImage(preview)
        self.canvas.config(width=preview.width, height=preview.height)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self._photo)
        names = ", ".join(f"{d.label} ({d.conf:.0%})" for d in dets)
        self.status.config(text=f"Found {len(dets)}: {names}")
        self.save_btn.config(state="normal")

    def save_cutouts(self):
        if not self.image_path or not self.detections:
            return
        folder = filedialog.askdirectory(title="Where to save the cutouts?")
        if not folder:
            return
        from PIL import Image as PILImage

        img = PILImage.open(self.image_path).convert("RGB")
        out = export_all(self.image_path, img, self.detections, folder)
        self.status.config(text=f"Saved to {out}")
        messagebox.showinfo("Mask Maker", f"Cutouts saved in:\n{out}\n\nEach object has:\n"
                                          "• a transparent cutout PNG\n• a black/white matte for GIMP/Photoshop")


def main():
    root = tk.Tk()
    try:
        style = ttk.Style(root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
    except Exception:  # noqa: BLE001
        pass
    MaskMakerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()