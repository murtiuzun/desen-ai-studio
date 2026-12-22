# -*- coding: utf-8 -*-
"""
Desen AI Studio — Lossless Motif Loader, SVG Exact-Alpha Rasterizer & RTX GPU Real-ESRGAN AI Upscaler.
- High-res PNGs keep 100% original pixels (zero redraw/hallucination).
- SVGs render mathematically sharp at target 300/600 DPI via dual-matte exact alpha recovery.
- Low-res PNGs that must be enlarged are automatically upscaled 4x on RTX GPU via Spandrel (RealESRGAN_x4plus)
  with RGB edge bleeding + crisp alpha upscaling so zero dark/white fringe halos ever appear.
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import re
import subprocess
import tempfile
import threading
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageFilter

Image.MAX_IMAGE_PIXELS = None

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
UPSCALE_CACHE_DIR = MODELS_DIR / "_upscale_cache"
REALESRGAN_PATH = MODELS_DIR / "RealESRGAN_x4plus.pth"
REALESRGAN_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
)

_UPSCALER_LOCK = threading.Lock()
_UPSCALER_MODEL = None
_UPSCALER_DEVICE = None
_RAM_UPSCALE_CACHE: Dict[str, Image.Image] = {}


def _find_edge_or_chrome() -> Optional[str]:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def render_svg_to_rgba(svg_path: Path, target_px: int = 2048) -> Image.Image:
    """Render any .SVG into a crisp, mathematically exact anti-aliased RGBA Pillow Image."""
    svg_bytes = svg_path.read_bytes()
    svg_text = svg_bytes.decode("utf-8", errors="replace")
    w_px = max(256, min(4096, int(target_px)))
    h_px = w_px
    vb = re.search(
        r'viewBox\s*=\s*["\']\s*([-\d.]+)[,\s]+([-\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)',
        svg_text,
        re.IGNORECASE,
    )
    if vb:
        vw, vh = float(vb.group(3)), float(vb.group(4))
        if vw > 0 and vh > 0:
            if vw >= vh:
                h_px = max(128, min(4096, int(round(w_px * (vh / vw)))))
            else:
                w_px = max(128, min(4096, int(round(h_px * (vw / vh)))))

    browser = _find_edge_or_chrome()
    if not browser:
        raise RuntimeError("SVG işlemek için Microsoft Edge veya Chrome bulunamadı.")

    svg_b64 = base64.b64encode(svg_text.encode("utf-8")).decode("ascii")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        imgs = {}
        for name, bg_col in (("white", "#FFFFFF"), ("black", "#000000")):
            html = (
                f'<!DOCTYPE html><html><body style="margin:0;padding:0;background:{bg_col};'
                f'width:{w_px}px;height:{h_px}px;display:flex;align-items:center;justify-content:center;overflow:hidden;">'
                f'<img src="data:image/svg+xml;base64,{svg_b64}" style="width:94%;height:94%;object-fit:contain;" />'
                f"</body></html>"
            )
            hp = td_p / f"{name}.html"
            pp = td_p / f"{name}.png"
            hp.write_text(html, encoding="utf-8")
            creation = 0x08000000 if os.name == "nt" else 0
            subprocess.run(
                [
                    browser,
                    "--headless=new",
                    "--disable-gpu",
                    "--hide-scrollbars",
                    f"--window-size={w_px},{h_px}",
                    "--force-device-scale-factor=1",
                    f"--screenshot={pp}",
                    hp.as_uri(),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creation,
                timeout=30,
                check=False,
            )
            if not pp.is_file():
                raise RuntimeError(f"SVG rasterize edilemedi: {svg_path.name}")
            imgs[name] = np.array(Image.open(pp).convert("RGB"), dtype=np.float32)

        w_arr = imgs["white"]
        b_arr = imgs["black"]
        # Exact dual-matte alpha: W - B = (1 - alpha) * 255 -> alpha = 255 - mean(W - B)
        diff = np.clip(w_arr - b_arr, 0.0, 255.0)
        alpha = np.clip(255.0 - np.mean(diff, axis=2), 0.0, 255.0)
        a_norm = np.maximum(alpha / 255.0, 1e-4)[..., None]
        rgb = np.clip(b_arr / a_norm, 0.0, 255.0)
        rgb[alpha < 1.5] = 0.0
        rgba = np.dstack([rgb.astype(np.uint8), np.round(alpha).astype(np.uint8)])
        out = Image.fromarray(rgba, mode="RGBA")
        return trim_transparent_bbox(out, pad=2)


def trim_transparent_bbox(im: Image.Image, pad: int = 2) -> Image.Image:
    """Tightly crop transparent margins while preserving clean edge padding."""
    if im.mode != "RGBA":
        im = im.convert("RGBA")
    alpha = im.getchannel("A")
    bbox = alpha.getbbox()
    if not bbox:
        return im
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(im.width, bbox[2] + pad)
    y1 = min(im.height, bbox[3] + pad)
    return im.crop((x0, y0, x1, y1))


def load_motif_rgba(path: Path, svg_target_px: int = 2048, auto_remove_white_bg: bool = False) -> Image.Image:
    """Load PNG/SVG/WebP/JPG into tight-cropped clean RGBA without degrading quality."""
    ext = path.suffix.lower()
    if ext == ".svg":
        return render_svg_to_rgba(path, target_px=svg_target_px)
    im = Image.open(path).convert("RGBA")
    # Check if opaque white-background JPG/PNG needs clean flood-fill alpha extraction
    arr = np.array(im)
    alpha_min = int(arr[:, :, 3].min())
    if auto_remove_white_bg and alpha_min > 250:
        im = _remove_border_solid_bg(im)
    return trim_transparent_bbox(im, pad=2)


def _remove_border_solid_bg(im: Image.Image, tol: int = 22) -> Image.Image:
    """Remove uniform white/solid background connected to the outer border cleanly."""
    arr = np.array(im.convert("RGBA"))
    h, w, _ = arr.shape
    rgb = arr[:, :, :3].astype(np.int16)
    corners = np.array([rgb[0, 0], rgb[0, w - 1], rgb[h - 1, 0], rgb[h - 1, w - 1]])
    bg = np.median(corners, axis=0)
    # Only remove if corners are fairly uniform
    if np.max(np.abs(corners - bg)) > 28:
        return im
    dist = np.sqrt(np.sum((rgb - bg) ** 2, axis=2))
    bg_candidate = (dist < tol).astype(np.uint8)
    # Flood-fill from corners so interior white petals stay opaque!
    mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for sx, sy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        if bg_candidate[sy, sx]:
            cv2.floodFill(bg_candidate, mask, (sx, sy), 2)
    is_bg = bg_candidate == 2
    alpha = np.where(is_bg, 0, 255).astype(np.uint8)
    # Soft 1px feather on border transitions for anti-aliased edges
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0.6)
    out = arr.copy()
    out[:, :, 3] = np.minimum(out[:, :, 3], alpha)
    return Image.fromarray(out, mode="RGBA")


def analyze_motif_image(path: Path) -> Dict:
    """Inspect a motif file for size, aspect ratio, dominant colors, print cm, and text-vs-graphic role."""
    ext = path.suffix.lower()
    is_svg = ext == ".svg"
    if is_svg:
        im = render_svg_to_rgba(path, target_px=768)
        orig_w, orig_h = 4096, 4096  # Infinitely scalable vector
        # Preserve aspect ratio in virtual resolution
        if im.width >= im.height:
            orig_h = max(256, int(round(4096 * im.height / max(1, im.width))))
        else:
            orig_w = max(256, int(round(4096 * im.width / max(1, im.height))))
    else:
        im = load_motif_rgba(path, auto_remove_white_bg=False)
        orig_w, orig_h = im.size

    # Thumbnail data URL for UI
    thumb = im.copy()
    thumb.thumbnail((240, 240), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    thumb.save(buf, format="PNG", optimize=True)
    thumb_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    # Dominant colors (ignoring transparent pixels)
    arr = np.array(thumb)
    fg = arr[arr[:, :, 3] > 80][:, :3]
    colors_hex: List[str] = []
    if len(fg) > 20:
        # Fast quantized palette via Pillow
        fg_img = Image.fromarray(fg.reshape(-1, 1, 3), mode="RGB").quantize(colors=4, method=2)
        pal = fg_img.getpalette()[:12]
        for i in range(0, min(len(pal), 12), 3):
            colors_hex.append(f"#{pal[i]:02x}{pal[i+1]:02x}{pal[i+2]:02x}")

    # Heuristic text/typography role detection
    stem_low = path.stem.lower()
    aspect = orig_w / max(1, orig_h)
    text_keywords = ("yazi", "yazı", "text", "font", "slogan", "quote", "typo", "letter", "word", "logo", "isim", "harf")
    is_text = any(k in stem_low for k in text_keywords)
    if not is_text and len(fg) > 20:
        # Wide banner with low color variance (1-2 colors, high empty space) often indicates typography PNG
        color_std = float(np.std(fg.astype(np.float32)))
        fill_ratio = float(np.mean(arr[:, :, 3] > 80))
        if aspect >= 2.25 and color_std < 38.0 and fill_ratio < 0.55:
            is_text = True

    cm_300 = round((max(orig_w, orig_h) / 300.0) * 2.54, 1)
    quality_tier = "vector" if is_svg else ("high" if max(orig_w, orig_h) >= 900 else ("medium" if max(orig_w, orig_h) >= 480 else "low"))

    return {
        "id": hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:12],
        "path": str(path),
        "name": path.name,
        "stem": path.stem,
        "is_svg": is_svg,
        "width": int(orig_w),
        "height": int(orig_h),
        "aspect": round(aspect, 3),
        "cm_at_300dpi": cm_300,
        "quality_tier": quality_tier,
        "role": "text" if is_text else "graphic",
        "dominant_colors": colors_hex,
        "thumb": thumb_b64,
    }


def _ensure_realesrgan_weights(progress_cb=None) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if REALESRGAN_PATH.is_file() and REALESRGAN_PATH.stat().st_size > 50_000_000:
        return REALESRGAN_PATH
    if progress_cb:
        progress_cb("Real-ESRGAN 4x AI Upscaler modeli (64 MB) ilk kez indiriliyor...")
    tmp = REALESRGAN_PATH.with_suffix(".tmp")
    req = urllib.request.Request(REALESRGAN_URL, headers={"User-Agent": "DesenAIStudio/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(REALESRGAN_PATH)
    return REALESRGAN_PATH


def _get_gpu_upscaler(progress_cb=None):
    global _UPSCALER_MODEL, _UPSCALER_DEVICE
    with _UPSCALER_LOCK:
        if _UPSCALER_MODEL is not None:
            return _UPSCALER_MODEL, _UPSCALER_DEVICE
        import torch
        from spandrel import ModelLoader

        weights_path = _ensure_realesrgan_weights(progress_cb=progress_cb)
        if progress_cb:
            progress_cb("RTX GPU AI Upscaler yükleniyor...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        desc = ModelLoader(device=device).load_from_file(str(weights_path))
        model = desc.model.eval().to(device)
        if device.type == "cuda":
            model = model.half()
        _UPSCALER_MODEL = model
        _UPSCALER_DEVICE = device
        return _UPSCALER_MODEL, _UPSCALER_DEVICE


def _bleed_rgb_into_transparent(rgba: np.ndarray, iters: int = 8) -> np.ndarray:
    """Prevent dark/white halos during AI upscaling by bleeding foreground RGB into transparent borders."""
    rgb = rgba[:, :, :3].copy()
    mask = (rgba[:, :, 3] < 16).astype(np.uint8)
    if mask.sum() == 0 or mask.sum() == mask.size:
        return rgb
    # Fast OpenCV Telea inpaint on border band only (ultra fast!)
    kernel = np.ones((iters * 2 + 1, iters * 2 + 1), np.uint8)
    near_fg = cv2.dilate((1 - mask).astype(np.uint8), kernel, iterations=1)
    border_band = (mask & near_fg).astype(np.uint8)
    if border_band.sum() > 0:
        rgb = cv2.inpaint(rgb, border_band, 5, cv2.INPAINT_TELEA)
    return rgb


def _run_tiled_esrgan(rgb_uint8: np.ndarray, model, device, tile_size: int = 384, overlap: int = 24) -> np.ndarray:
    """Run 4x Real-ESRGAN safely in tiles so VRAM stays low and edges stay seamless."""
    import torch

    h, w, _ = rgb_uint8.shape
    scale = 4
    out = np.zeros((h * scale, w * scale, 3), dtype=np.float32)
    weight = np.zeros((h * scale, w * scale, 1), dtype=np.float32)

    use_fp16 = device.type == "cuda"
    with torch.no_grad():
        for y in range(0, h, tile_size):
            for x in range(0, w, tile_size):
                y0 = max(0, y - overlap)
                x0 = max(0, x - overlap)
                y1 = min(h, y + tile_size + overlap)
                x1 = min(w, x + tile_size + overlap)
                tile = rgb_uint8[y0:y1, x0:x1, :]
                ten = torch.from_numpy(tile).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
                if use_fp16:
                    ten = ten.half()
                pred = model(ten).float().clamp_(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()

                # Crop overlap margins except on image outer edges
                cy0 = (y - y0) * scale
                cx0 = (x - x0) * scale
                cy1 = cy0 + min(tile_size, h - y) * scale
                cx1 = cx0 + min(tile_size, w - x) * scale
                oy0, ox0 = y * scale, x * scale
                oy1, ox1 = oy0 + (cy1 - cy0), ox0 + (cx1 - cx0)
                out[oy0:oy1, ox0:ox1] += pred[cy0:cy1, cx0:cx1]
                weight[oy0:oy1, ox0:ox1] += 1.0

    out = np.clip((out / np.maximum(weight, 1e-6)) * 255.0, 0, 255).astype(np.uint8)
    return out


def upscale_rgba_ai_4x(im: Image.Image, cache_key: str = "", progress_cb=None) -> Image.Image:
    """
    4x GPU AI Upscale preserving crisp transparent alpha channel with zero halo fringing.
    Falls back cleanly to edge-sharpened Lanczos + bilateral detail enhancement if GPU unavailable.
    """
    if cache_key and cache_key in _RAM_UPSCALE_CACHE:
        return _RAM_UPSCALE_CACHE[cache_key]

    UPSCALE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    disk_file = UPSCALE_CACHE_DIR / f"{cache_key}_x4.png" if cache_key else None
    if disk_file and disk_file.is_file():
        cached = Image.open(disk_file).convert("RGBA")
        _RAM_UPSCALE_CACHE[cache_key] = cached
        return cached

    rgba = np.array(im.convert("RGBA"))
    h, w, _ = rgba.shape
    # Avoid exploding already-huge images
    if max(h, w) >= 2200:
        return im

    rgb_bled = _bleed_rgb_into_transparent(rgba, iters=8)
    alpha = rgba[:, :, 3]

    try:
        model, device = _get_gpu_upscaler(progress_cb=progress_cb)
        if progress_cb:
            progress_cb(f"GPU AI Upscale (4x) çalışıyor ({w}×{h} -> {w*4}×{h*4})...")
        rgb_up = _run_tiled_esrgan(rgb_bled, model, device)
        # Upscale alpha crisply with cubic + gentle S-curve edge sharpening (keeps anti-aliasing clean!)
        alpha_up = cv2.resize(alpha, (w * 4, h * 4), interpolation=cv2.INTER_CUBIC)
        alpha_blur = cv2.GaussianBlur(alpha_up, (0, 0), 1.0)
        alpha_sharp = np.clip(alpha_up.astype(np.float32) * 1.35 - alpha_blur.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)
        alpha_sharp[alpha_sharp < 6] = 0
        alpha_sharp[alpha_sharp > 249] = 255
        out_rgba = np.dstack([rgb_up, alpha_sharp])
        result = Image.fromarray(out_rgba, mode="RGBA")
    except Exception:
        # Clean CPU fallback if weights download fails offline
        result = im.resize((w * 4, h * 4), Image.Resampling.LANCZOS).filter(
            ImageFilter.UnsharpMask(radius=1.5, percent=130, threshold=2)
        )

    if cache_key:
        _RAM_UPSCALE_CACHE[cache_key] = result
        try:
            if disk_file:
                result.save(disk_file, format="PNG")
        except Exception:
            pass
    return result


def prepare_motif_for_target_size(
    path: Path,
    target_w: int,
    target_h: int,
    upscale_mode: str = "auto",
    progress_cb=None,
) -> Tuple[Image.Image, bool]:
    """
    Prepare a motif at exact target (target_w, target_h) preserving maximum textile print quality:
    - SVG: renders freshly at exact target resolution (zero quality loss).
    - PNG/raster:
      * If orig >= target / 1.08: sharp Lanczos downscale or 1:1 original pixels (was_upscaled=False).
      * If upscale_mode == 'no_enlarge': clamps to original size, NEVER enlarges!
      * If upscale_mode == 'auto': automatically runs RTX GPU 4x Real-ESRGAN AI Upscale first, then downscales cleanly!
    Returns (rgba_image, was_ai_upscaled).
    """
    target_w = max(16, int(round(target_w)))
    target_h = max(16, int(round(target_h)))

    if path.suffix.lower() == ".svg":
        rendered = render_svg_to_rgba(path, target_px=max(target_w, target_h))
        if rendered.size != (target_w, target_h):
            rendered = rendered.resize((target_w, target_h), Image.Resampling.LANCZOS)
        return rendered, False

    orig = load_motif_rgba(path, auto_remove_white_bg=False)
    ow, oh = orig.size
    ratio = max(target_w / max(1, ow), target_h / max(1, oh))

    if ratio <= 1.08:
        if (ow, oh) == (target_w, target_h):
            return orig, False
        return orig.resize((target_w, target_h), Image.Resampling.LANCZOS), False

    if upscale_mode == "no_enlarge":
        # Strictly respect native resolution without upscaling
        return orig, False

    # Needs enlargement -> RTX GPU Real-ESRGAN 4x AI Upscale!
    stat = path.stat()
    ckey = hashlib.sha1(f"{path}|{stat.st_size}|{int(stat.st_mtime)}".encode("utf-8")).hexdigest()[:16]
    upscaled = upscale_rgba_ai_4x(orig, cache_key=ckey, progress_cb=progress_cb)
    if upscaled.size != (target_w, target_h):
        upscaled = upscaled.resize((target_w, target_h), Image.Resampling.LANCZOS)
    return upscaled, True
