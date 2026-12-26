"""Robust user image preprocessing to MNIST 28x28 format with blank/invalid detection."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy.ndimage import center_of_mass, shift


@dataclass
class PreprocessResult:
    ok: bool
    error: str
    img_28x28: Optional[np.ndarray]          # float32 in [0, 1], shape (28, 28)
    raw_preview: Optional[np.ndarray]        # uint8 RGB/gray preview
    auto_inverted: bool = False
    active_pixels: int = 0
    ink_ratio: float = 0.0
    bbox: Optional[Tuple[int, int, int, int]] = None
    com_shift: Optional[Tuple[float, float]] = None


def decode_data_url_image(data_url: str) -> Tuple[Optional[Image.Image], str]:
    """Decode a canvas PNG data URL safely."""
    if not data_url or not isinstance(data_url, str):
        return None, "No drawing received from canvas."
    if "," not in data_url:
        return None, "Malformed image data URL."
    try:
        _, b64 = data_url.split(",", 1)
        raw = base64.b64decode(b64)
        img = Image.open(io.BytesIO(raw))
        img.load()
        return img, ""
    except Exception as exc:
        return None, f"Could not decode canvas image: {exc}"


def load_uploaded_image(uploaded_file) -> Tuple[Optional[Image.Image], str]:
    """Open an uploaded image file safely, rejecting non-images or empty bytes."""
    if uploaded_file is None:
        return None, "Please upload an image file (PNG, JPG, BMP, or WEBP)."
    try:
        data = uploaded_file.getvalue()
        if not data or len(data) == 0:
            return None, "The uploaded file is empty."
        img = Image.open(io.BytesIO(data))
        img.load()
        return img, ""
    except (UnidentifiedImageError, OSError) as exc:
        return None, f"Invalid or corrupted image file: {exc}"
    except Exception as exc:
        return None, f"Unexpected error reading upload: {exc}"


def preprocess_to_mnist(
    pil_img: Image.Image,
    is_canvas_white_on_black: bool = False,
) -> PreprocessResult:
    """
    Convert an arbitrary PIL image (drawn canvas or uploaded photo) into
    MNIST convention: 28x28 float32 [0, 1], white digit on black background,
    aspect-preserving 20x20 bounding box centered by center of mass at (14, 14).
    Rejects blank, uniform, or near-empty inputs clearly.
    """
    if pil_img is None:
        return PreprocessResult(False, "No image provided.", None, None)

    try:
        w, h = pil_img.size
        if w < 4 or h < 4:
            return PreprocessResult(
                False,
                f"Image is too small ({w}×{h} px). Please provide at least a 4×4 pixel image.",
                None,
                None,
            )

        # Composite transparent images cleanly onto black (canvas) or white (upload)
        if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
            rgba = pil_img.convert("RGBA")
            bg_color = (0, 0, 0, 255) if is_canvas_white_on_black else (255, 255, 255, 255)
            bg = Image.new("RGBA", rgba.size, bg_color)
            bg.alpha_composite(rgba)
            gray_img = bg.convert("L")
            preview_rgb = np.array(bg.convert("RGB"), dtype=np.uint8)
        else:
            gray_img = ImageOps.exif_transpose(pil_img).convert("L")
            preview_rgb = np.array(gray_img.convert("RGB"), dtype=np.uint8)

        arr = np.array(gray_img, dtype=np.float32)

        # Reject uniform / completely blank images
        ptp = float(arr.max() - arr.min())
        if ptp < 12.0:
            return PreprocessResult(
                False,
                "Input appears blank or nearly uniform. Please draw a clear digit or upload an image with visible contrast.",
                None,
                preview_rgb,
            )

        # Auto-invert bright-background uploads so digit is white on black
        auto_inverted = False
        if not is_canvas_white_on_black:
            border_pixels = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
            if float(np.median(border_pixels)) > 127.0 or float(np.mean(arr)) > 140.0:
                arr = 255.0 - arr
                auto_inverted = True

        # Contrast normalization
        arr = (arr - arr.min()) / max(float(arr.max() - arr.min()), 1e-6) * 255.0
        # Soft noise threshold so faint paper/JPEG background becomes pure 0
        arr[arr < 25.0] = 0.0

        # Locate foreground ink bounding box
        mask = arr > 20.0
        ys, xs = np.where(mask)
        if len(ys) < 8:
            return PreprocessResult(
                False,
                "Too few visible stroke pixels detected. Please draw a larger, clearer digit.",
                None,
                preview_rgb,
            )

        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = arr[y0:y1, x0:x1]
        ch, cw = crop.shape
        if ch < 2 or cw < 2:
            return PreprocessResult(
                False,
                "Detected stroke region is too thin or small to recognize.",
                None,
                preview_rgb,
            )

        # Resize longest side to 20 pixels preserving aspect ratio (MNIST convention)
        scale = 20.0 / float(max(ch, cw))
        new_h = max(1, int(round(ch * scale)))
        new_w = max(1, int(round(cw * scale)))
        crop_pil = Image.fromarray(crop.astype(np.uint8), mode="L").resize(
            (new_w, new_h), resample=Image.Resampling.LANCZOS
        )
        canvas28 = np.zeros((28, 28), dtype=np.float32)
        py = (28 - new_h) // 2
        px = (28 - new_w) // 2
        canvas28[py : py + new_h, px : px + new_w] = np.array(crop_pil, dtype=np.float32)

        # Center by center of mass at (13.5, 13.5)
        cy, cx = center_of_mass(canvas28)
        dy, dx = 0.0, 0.0
        if np.isfinite(cy) and np.isfinite(cx):
            dy = float(13.5 - cy)
            dx = float(13.5 - cx)
            canvas28 = shift(canvas28, shift=(dy, dx), order=1, mode="constant", cval=0.0)

        canvas28 = np.clip(canvas28 / 255.0, 0.0, 1.0).astype(np.float32)
        active = int((canvas28 > 0.1).sum())
        if active < 8:
            return PreprocessResult(
                False,
                "Processed 28×28 image has almost no active ink pixels. Please try a thicker stroke.",
                None,
                preview_rgb,
            )

        return PreprocessResult(
            ok=True,
            error="",
            img_28x28=canvas28,
            raw_preview=preview_rgb,
            auto_inverted=auto_inverted,
            active_pixels=active,
            ink_ratio=float(active) / 784.0,
            bbox=(x0, y0, x1, y1),
            com_shift=(round(dx, 2), round(dy, 2)),
        )
    except Exception as exc:
        return PreprocessResult(False, f"Preprocessing failed: {exc}", None, None)


def wrap_mnist_array(img_28x28_raw: np.ndarray) -> PreprocessResult:
    """Wrap an existing official MNIST test image (784 or 28x28 in [0,255])."""
    arr = np.asarray(img_28x28_raw, dtype=np.float32).reshape(28, 28)
    norm = np.clip(arr / 255.0, 0.0, 1.0).astype(np.float32)
    preview = np.stack([arr.astype(np.uint8)] * 3, axis=-1)
    active = int((norm > 0.1).sum())
    return PreprocessResult(
        ok=True,
        error="",
        img_28x28=norm,
        raw_preview=preview,
        auto_inverted=False,
        active_pixels=active,
        ink_ratio=float(active) / 784.0,
        bbox=(0, 0, 28, 28),
        com_shift=(0.0, 0.0),
    )
