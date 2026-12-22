# -*- coding: utf-8 -*-
"""
Desen AI Studio — Lossless High-DPI Textile Pattern & Procedural Plaid/Ekose Engine.
- Generates mathematically seamless (exact periodic) Tartan, Classic Ekose, Diagonal Plaid, Gingham & Stripes at any DPI.
- Computes balanced, collision-free placements for Seamless Half-Drop, Seamless Grid, Seamless Toss,
  Border Bottom (Etek Ucu), Border Both, T-Shirt Front Placement & Shorts Placement.
- Respects Text/Typography vs Floral/Graphic motif roles automatically.
- Renders fast interactive previews (1x1 & 2x2 Metraj Tekrar Kontrol) AND exact 100-600 DPI Multi-Layer .PSD / .PSB + Flat .PNG/.TIF/.JPG.
"""
from __future__ import annotations

import base64
import io
import math
import random
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from psd_writer import PsdLayerSpec, write_psd_or_psb
from upscale_engine import load_motif_rgba, prepare_motif_for_target_size

Image.MAX_IMAGE_PIXELS = None


def _hex_to_rgba(hx: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    hx = (hx or "#F6F3EC").strip().lstrip("#")
    if len(hx) == 3:
        hx = "".join(c * 2 for c in hx)
    if len(hx) != 6:
        return (246, 243, 236, alpha)
    try:
        return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16), alpha)
    except ValueError:
        return (246, 243, 236, alpha)


def _blend_over(dst: np.ndarray, color_rgb: Tuple[int, int, int], alpha_mask: np.ndarray) -> None:
    """Alpha-blend a solid RGB color onto float32 RGB canvas using alpha_mask in [0..1]."""
    a = alpha_mask[..., None]
    c = np.array(color_rgb, dtype=np.float32)[None, None, :]
    dst[:] = dst * (1.0 - a) + c * a


def generate_background_layers(
    width_px: int,
    height_px: int,
    plan: Dict,
) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[Image.Image]]:
    """
    Returns (solid_base_rgba, overlay_texture_rgba_or_None) so Photoshop PSD keeps:
      - Layer 1: Zemin Rengi (solid color)
      - Layer 2: Ekose / Doku Deseni (separate toggleable transparent layer!)
    Every plaid/stripe period divides width_px & height_px cleanly so 2x2 metraj tiling is 100% seamless!
    """
    bg_style = plan.get("bg_style", "solid")
    if bg_style == "transparent":
        return None, None

    c1 = _hex_to_rgba(plan.get("bg_color", "#F6F3EC"), 255)
    c2 = _hex_to_rgba(plan.get("bg_color2", "#1A2233"), 255)
    c3 = _hex_to_rgba(plan.get("plaid_accent", "#B51E2B"), 255)
    plaid_scale = float(plan.get("plaid_scale", 1.0))
    weave = bool(plan.get("weave_texture", True))

    if bg_style == "solid":
        return c1, None

    if bg_style == "gradient":
        y_grad = np.linspace(0.0, 1.0, height_px, dtype=np.float32)[:, None, None]
        rgb1 = np.array(c1[:3], dtype=np.float32)[None, None, :]
        rgb2 = np.array(c2[:3], dtype=np.float32)[None, None, :]
        grad = np.broadcast_to(rgb1 * (1.0 - y_grad) + rgb2 * y_grad, (height_px, width_px, 3)).copy()
        rgba = np.dstack([np.clip(grad, 0, 255).astype(np.uint8), np.full((height_px, width_px), 255, dtype=np.uint8)])
        return c1, Image.fromarray(rgba, mode="RGBA")

    # Compute exact integer repeat counts so plaid/stripes wrap 100% seamlessly at all edges!
    target_period = max(48, int(round(min(width_px, height_px) / 4.0 * plaid_scale)))
    rep_x = max(2, int(round(width_px / target_period)))
    rep_y = max(2, int(round(height_px / target_period)))

    u = (np.linspace(0.0, rep_x, width_px, endpoint=False, dtype=np.float32) % 1.0)[None, :]  # (1, W)
    v = (np.linspace(0.0, rep_y, height_px, endpoint=False, dtype=np.float32) % 1.0)[:, None]  # (H, 1)

    # Render overlay with true RGBA alpha so base color layer underneath stays editable in Photoshop!
    overlay_rgb = np.zeros((height_px, width_px, 3), dtype=np.float32)
    overlay_a = np.zeros((height_px, width_px), dtype=np.float32)

    def paint_band(mask_2d: np.ndarray, rgb: Tuple[int, int, int], opacity: float):
        a_src = mask_2d.astype(np.float32) * opacity
        # Porter-Duff over onto transparent overlay
        out_a = a_src + overlay_a * (1.0 - a_src)
        safe = np.maximum(out_a, 1e-5)
        col = np.array(rgb, dtype=np.float32)[None, None, :]
        overlay_rgb[:] = (col * a_src[..., None] + overlay_rgb * overlay_a[..., None] * (1.0 - a_src[..., None])) / safe[..., None]
        overlay_a[:] = out_a

    if bg_style == "tartan":
        # Classic luxury woven Scottish/Burberry-style tartan sett (warp + weft cross)
        # Wide primary bands
        m_u_main = (np.abs(u - 0.25) < 0.095) | (np.abs(u - 0.75) < 0.042)
        m_v_main = (np.abs(v - 0.25) < 0.095) | (np.abs(v - 0.75) < 0.042)
        # Twin inner dark stripes
        m_u_twin = (np.abs(u - 0.20) < 0.016) | (np.abs(u - 0.30) < 0.016)
        m_v_twin = (np.abs(v - 0.20) < 0.016) | (np.abs(v - 0.30) < 0.016)
        # Crisp white/cream highlight lines
        m_u_hi = (np.abs(u - 0.25) < 0.014)
        m_v_hi = (np.abs(v - 0.25) < 0.014)
        # Signature crimson/accent overcheck
        m_u_acc = (np.abs(u - 0.75) < 0.014)
        m_v_acc = (np.abs(v - 0.75) < 0.014)

        paint_band(np.broadcast_to(m_u_main, (height_px, width_px)), c2[:3], 0.34)
        paint_band(np.broadcast_to(m_v_main, (height_px, width_px)), c2[:3], 0.34)
        paint_band(np.broadcast_to(m_u_twin, (height_px, width_px)), c2[:3], 0.58)
        paint_band(np.broadcast_to(m_v_twin, (height_px, width_px)), c2[:3], 0.58)
        paint_band(np.broadcast_to(m_u_hi, (height_px, width_px)), (250, 248, 244), 0.45)
        paint_band(np.broadcast_to(m_v_hi, (height_px, width_px)), (250, 248, 244), 0.45)
        paint_band(np.broadcast_to(m_u_acc, (height_px, width_px)), c3[:3], 0.76)
        paint_band(np.broadcast_to(m_v_acc, (height_px, width_px)), c3[:3], 0.76)

    elif bg_style == "diagonal_plaid":
        # Seamless 45-degree diagonal tartan (exact periodic in u+v and u-v!)
        d1 = (u + v) % 1.0
        d2 = (u - v) % 1.0
        m1 = (np.abs(d1 - 0.25) < 0.08) | (np.abs(d1 - 0.75) < 0.035)
        m2 = (np.abs(d2 - 0.25) < 0.08) | (np.abs(d2 - 0.75) < 0.035)
        a1 = (np.abs(d1 - 0.75) < 0.014)
        a2 = (np.abs(d2 - 0.75) < 0.014)
        paint_band(m1, c2[:3], 0.36)
        paint_band(m2, c2[:3], 0.36)
        paint_band(a1, c3[:3], 0.72)
        paint_band(a2, c3[:3], 0.72)

    elif bg_style == "gingham":
        # Classic pötikare (gingham) with deeper intersection squares
        gu = (np.linspace(0.0, rep_x * 2, width_px, endpoint=False, dtype=np.float32) % 1.0)[None, :] < 0.5
        gv = (np.linspace(0.0, rep_y * 2, height_px, endpoint=False, dtype=np.float32) % 1.0)[:, None] < 0.5
        paint_band(np.broadcast_to(gu, (height_px, width_px)), c2[:3], 0.38)
        paint_band(np.broadcast_to(gv, (height_px, width_px)), c2[:3], 0.38)

    elif bg_style == "stripes_v":
        su = (np.linspace(0.0, rep_x * 3, width_px, endpoint=False, dtype=np.float32) % 1.0)[None, :]
        paint_band(np.broadcast_to(su < 0.26, (height_px, width_px)), c2[:3], 0.55)
        paint_band(np.broadcast_to((su > 0.32) & (su < 0.37), (height_px, width_px)), c3[:3], 0.45)

    elif bg_style == "stripes_h":
        sv = (np.linspace(0.0, rep_y * 3, height_px, endpoint=False, dtype=np.float32) % 1.0)[:, None]
        paint_band(np.broadcast_to(sv < 0.26, (height_px, width_px)), c2[:3], 0.55)
        paint_band(np.broadcast_to((sv > 0.32) & (sv < 0.37), (height_px, width_px)), c3[:3], 0.45)

    # Subtle authentic 2/2 diagonal textile twill weave micro-texture on the plaid bands
    if weave and width_px <= 14000 and height_px <= 14000:
        yy = np.arange(height_px, dtype=np.int32)[:, None]
        xx = np.arange(width_px, dtype=np.int32)[None, :]
        twill = (((xx + yy) % 4) < 2).astype(np.float32)
        overlay_a *= (0.88 + 0.12 * twill)

    rgba_out = np.dstack([
        np.clip(overlay_rgb, 0, 255).astype(np.uint8),
        np.clip(overlay_a * 255.0, 0, 255).astype(np.uint8),
    ])
    return c1, Image.fromarray(rgba_out, mode="RGBA")


def _toroidal_dist(x1: float, y1: float, x2: float, y2: float, wrap_x: bool, wrap_y: bool) -> float:
    dx = abs(x1 - x2)
    dy = abs(y1 - y2)
    if wrap_x:
        dx = min(dx, 1.0 - dx)
    if wrap_y:
        dy = min(dy, 1.0 - dy)
    return math.hypot(dx, dy)


def generate_placements(
    motifs: List[Dict],
    plan: Dict,
    width_cm: float,
    height_cm: float,
    dpi: int,
    seed: Optional[int] = None,
    upscale_mode: str = "auto",
) -> List[Dict]:
    """
    Generate balanced, collision-aware motif placement list in normalized [0..1] canvas coords.
    Each placement includes: id, motif_id, name, path, x, y, size_frac, angle, opacity, flip_x, role, wrap_x, wrap_y.
    """
    if not motifs:
        return []
    rng = random.Random(seed if seed is not None else random.randint(1, 999999))
    layout = plan.get("layout_mode", "seamless_half_drop")
    density = plan.get("density", "medium")
    scale_mult = float(plan.get("motif_scale", 1.0))
    rot_mode = plan.get("rotation_mode", "natural")
    if plan.get("upscale_hint") == "no_enlarge":
        upscale_mode = "no_enlarge"

    canvas_w_px = max(256, int(round((width_cm / 2.54) * dpi)))
    canvas_h_px = max(256, int(round((height_cm / 2.54) * dpi)))
    ref_dim = min(canvas_w_px, canvas_h_px)

    text_motifs = [m for m in motifs if m.get("role") == "text"]
    graphic_motifs = [m for m in motifs if m.get("role") != "text"]
    if not graphic_motifs:
        graphic_motifs = list(motifs)

    angle_counter = [0]

    def pick_angle(m: Dict) -> float:
        idx_c = angle_counter[0]
        angle_counter[0] += 1
        is_text = m.get("role") == "text"

        if rot_mode == "upright":
            return 0.0 if is_text else round(rng.uniform(-6.0, 6.0), 1)
        if rot_mode in ("two_way", "two_way_mirror"):
            # Balanced 50/50 alternating 0° (düz) and 180° (ters) — true textile two-way repeat!
            base = 0.0 if (idx_c % 2 == 0) else 180.0
            jitter = rng.uniform(-7.0, 7.0) if is_text else rng.uniform(-14.0, 14.0)
            return round((base + jitter) % 360.0, 1)
        if rot_mode == "four_way":
            # Crisp 0° / 90° / 180° / 270° four-way textile repeat
            base = (idx_c % 4) * 90.0
            jitter = rng.uniform(-5.0, 5.0) if is_text else rng.uniform(-10.0, 10.0)
            return round((base + jitter) % 360.0, 1)
        if rot_mode == "full360":
            return round(rng.uniform(0.0, 360.0), 1)
        # Default 'natural'
        if is_text:
            return round(rng.uniform(-9.0, 9.0), 1)
        return round(rng.uniform(-32.0, 32.0), 1)

    def pick_flip(m: Dict, default_prob: float = 0.4) -> bool:
        # Never horizontally mirror text (otherwise letters read backwards!)
        if m.get("role") == "text":
            return False
        if rot_mode == "two_way_mirror":
            return (angle_counter[0] % 2 == 1)
        if rot_mode == "upright":
            return False
        return rng.random() < default_prob

    def clamp_size_frac(m: Dict, desired_frac: float) -> float:
        if upscale_mode == "no_enlarge" and not m.get("is_svg"):
            max_native = max(m["width"], m["height"]) / max(1.0, float(ref_dim))
            return max(0.05, min(desired_frac, max_native))
        return max(0.06, min(0.72, desired_frac))

    placements: List[Dict] = []

    def add_item(m: Dict, x: float, y: float, size_frac: float, angle: float, wrap_x: bool, wrap_y: bool, flip_x: bool = False):
        sf = clamp_size_frac(m, size_frac)
        placements.append({
            "id": uuid.uuid4().hex[:10],
            "motif_id": m["id"],
            "name": m["stem"],
            "path": m["path"],
            "role": m.get("role", "graphic"),
            "is_svg": bool(m.get("is_svg", False)),
            "x": round(float(x), 4),
            "y": round(float(y), 4),
            "size_frac": round(float(sf), 4),
            "angle": round(float(angle), 1),
            "opacity": 1.0,
            "flip_x": bool(flip_x),
            "wrap_x": bool(wrap_x),
            "wrap_y": bool(wrap_y),
        })

    # --- MODE 1: PLACEMENT T-SHIRT / SINGLE HERO GRAPHIC ---
    if layout == "placement_tshirt":
        # Place surrounding floral/graphic bouquet ABOVE & BELOW text corridor, then put typography cleanly ON TOP!
        if text_motifs:
            tm = text_motifs[0]
            n_ring = max(6, min(14, len(graphic_motifs) * (3 if density == "high" else (2 if density == "medium" else 1))))
            top_n = n_ring // 2
            bot_n = n_ring - top_n
            for row_idx, (cnt, y_center) in enumerate(((top_n, 0.25), (bot_n, 0.75))):
                for j in range(cnt):
                    m = graphic_motifs[(row_idx * top_n + j) % len(graphic_motifs)]
                    x_span = 0.64
                    px = (0.50 - x_span / 2.0) + (x_span * (j + 0.5) / max(1, cnt)) + rng.uniform(-0.04, 0.04)
                    # Gentle arch around center text
                    arch = -0.05 if row_idx == 0 else 0.05
                    dist_mid = abs(px - 0.50) / 0.35
                    py = y_center + arch * (1.0 - min(1.0, dist_mid)) + rng.uniform(-0.03, 0.03)
                    px = min(0.84, max(0.16, px))
                    py = min(0.86, max(0.14, py))
                    add_item(m, px, py, rng.uniform(0.16, 0.24) * scale_mult, pick_angle(m), False, False, rng.random() < 0.35)
            # Typography sits crisply ON TOP at center (never occluded!)
            add_item(tm, 0.50, 0.50, 0.68 * scale_mult, 0.0, False, False, False)
        else:
            # Rich centered bouquet / hero cluster
            hero = graphic_motifs[0]
            add_item(hero, 0.50, 0.48, 0.44 * scale_mult, rng.uniform(-10, 10), False, False, False)
            count = 10 if density == "high" else (7 if density == "medium" else 4)
            for i in range(count):
                m = graphic_motifs[(i + 1) % len(graphic_motifs)]
                theta = (2.0 * math.pi * i / count) + rng.uniform(-0.22, 0.22)
                rad = rng.uniform(0.20, 0.32)
                px = min(0.84, max(0.16, 0.50 + math.cos(theta) * rad))
                py = min(0.84, max(0.16, 0.48 + math.sin(theta) * rad * 1.05))
                sf = rng.uniform(0.18, 0.28) * scale_mult
                add_item(m, px, py, sf, pick_angle(m), False, False, rng.random() < 0.4)
        return placements

    # --- MODE 2: PLACEMENT SHORTS (Dynamic lower-corner / leg graphic) ---
    if layout == "placement_shorts":
        count = 9 if density == "high" else (6 if density == "medium" else 4)
        for i in range(count):
            m = motifs[i % len(motifs)]
            px = rng.uniform(0.18, 0.82)
            py = rng.uniform(0.42, 0.86)
            sf = rng.uniform(0.16, 0.26) * scale_mult
            add_item(m, px, py, sf, pick_angle(m), False, False, pick_flip(m, 0.4))
        return placements

    # --- MODE 3: BORDER BOTTOM (Etek Ucu / Kenar Metraj — horizontal seamless only!) ---
    if layout in ("border_bottom", "border_both"):
        bands = [(0.86, 0.94, 0.22, 0.29, 6 if density == "high" else 5),
                 (0.68, 0.80, 0.16, 0.22, 5 if density == "high" else 4),
                 (0.46, 0.62, 0.11, 0.16, 4 if density == "high" else 2)]
        if layout == "border_both":
            bands.extend([
                (0.06, 0.14, 0.20, 0.26, 5),
                (0.20, 0.32, 0.14, 0.19, 3),
            ])
        idx = 0
        for y_min, y_max, s_min, s_max, n_row in bands:
            step = 1.0 / max(1, n_row)
            for j in range(n_row):
                m = motifs[idx % len(motifs)]
                idx += 1
                px = (j * step + rng.uniform(0.15, 0.85) * step) % 1.0
                py = rng.uniform(y_min, y_max)
                sf = rng.uniform(s_min, s_max) * scale_mult
                ang = pick_angle(m)
                add_item(m, px, py, sf, ang, True, False, pick_flip(m, 0.4))
        return placements

    # --- MODE 4: SEAMLESS GRID / HALF-DROP / TOSS (True 4-Edge Seamless Metraj!) ---
    if layout == "seamless_grid":
        cols = 5 if density == "high" else (4 if density == "medium" else 3)
        rows = cols
        base_sf = (0.76 / cols) * scale_mult
        idx = 0
        for r in range(rows):
            for c in range(cols):
                m = motifs[idx % len(motifs)]
                idx += 1
                px = (c + 0.5) / cols
                py = (r + 0.5) / rows
                add_item(m, px, py, base_sf, pick_angle(m), True, True, pick_flip(m, 0.0))
        return placements

    if layout == "seamless_half_drop":
        cols = 5 if density == "high" else (4 if density == "medium" else 3)
        rows = cols
        base_sf = (0.86 / cols) * scale_mult
        idx = 0
        for c in range(cols):
            y_shift = 0.5 / rows if (c % 2 == 1) else 0.0
            for r in range(rows):
                m = motifs[idx % len(motifs)]
                idx += 1
                jx = rng.uniform(-0.14, 0.14) / cols
                jy = rng.uniform(-0.14, 0.14) / rows
                px = ((c + 0.5) / cols + jx) % 1.0
                py = ((r + 0.5) / rows + y_shift + jy) % 1.0
                sf = base_sf * rng.uniform(0.84, 1.15)
                add_item(m, px, py, sf, pick_angle(m), True, True, pick_flip(m, 0.45))
        return placements

    # Default: seamless_toss (Collision-Free Toroidal Poisson Distribution!)
    target_n = 24 if density == "high" else (16 if density == "medium" else 10)
    base_sf = (0.19 if density == "high" else (0.23 if density == "medium" else 0.27)) * scale_mult
    min_dist = base_sf * (0.72 if density == "high" else (0.86 if density == "medium" else 1.02))

    placed_pts: List[Tuple[float, float, float]] = []
    for i in range(target_n):
        m = motifs[i % len(motifs)]
        sf = clamp_size_frac(m, base_sf * rng.uniform(0.78, 1.22))
        best_pt = None
        best_clearance = -1.0
        for _ in range(45):
            cx, cy = rng.random(), rng.random()
            if not placed_pts:
                best_pt = (cx, cy)
                break
            d_min = min(_toroidal_dist(cx, cy, px, py, True, True) - (sf + psf) * 0.35 for px, py, psf in placed_pts)
            if d_min >= min_dist * 0.45:
                best_pt = (cx, cy)
                break
            if d_min > best_clearance:
                best_clearance = d_min
                best_pt = (cx, cy)
        px, py = best_pt
        placed_pts.append((px, py, sf))
        add_item(m, px, py, sf, pick_angle(m), True, True, rng.random() < 0.45 and m.get("role") != "text")

    return placements


def _render_single_placement_onto(
    canvas: Image.Image,
    motif_img: Image.Image,
    p: Dict,
    canvas_w: int,
    canvas_h: int,
) -> None:
    """Alpha-composite a placement (with exact seamless toroidal edge wrap) onto canvas."""
    im = motif_img
    if p.get("flip_x"):
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    ang = float(p.get("angle", 0.0))
    if abs(ang) > 0.2:
        im = im.rotate(-ang, resample=Image.Resampling.BICUBIC, expand=True)
    op = float(p.get("opacity", 1.0))
    if op < 0.99:
        a = im.getchannel("A").point(lambda v: int(v * op))
        im = im.copy()
        im.putalpha(a)

    cx = int(round(float(p["x"]) * canvas_w))
    cy = int(round(float(p["y"]) * canvas_h))
    pw, ph = im.size
    offsets_x = (-canvas_w, 0, canvas_w) if p.get("wrap_x") else (0,)
    offsets_y = (-canvas_h, 0, canvas_h) if p.get("wrap_y") else (0,)

    for ox in offsets_x:
        for oy in offsets_y:
            left = cx - pw // 2 + ox
            top = cy - ph // 2 + oy
            if left + pw <= 0 or top + ph <= 0 or left >= canvas_w or top >= canvas_h:
                continue
            canvas.alpha_composite(im, dest=(left, top))


def render_preview(
    plan: Dict,
    placements: List[Dict],
    width_cm: float,
    height_cm: float,
    preview_max_px: int = 920,
    tile_2x2: bool = False,
) -> Dict:
    """Fast high-clarity interactive preview (1x1 or 2x2 Metraj Repeat Verification)."""
    aspect = width_cm / max(1.0, height_cm)
    if aspect >= 1.0:
        pw = preview_max_px
        ph = max(256, int(round(preview_max_px / aspect)))
    else:
        ph = preview_max_px
        pw = max(256, int(round(preview_max_px * aspect)))

    solid_rgba, overlay_im = generate_background_layers(pw, ph, plan)
    if solid_rgba is not None:
        canvas = Image.new("RGBA", (pw, ph), solid_rgba)
    else:
        canvas = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    if overlay_im is not None:
        canvas.alpha_composite(overlay_im)

    # Load each unique motif once for preview speed
    loaded: Dict[str, Image.Image] = {}
    ref_dim = min(pw, ph)
    for p in placements:
        mpath = Path(p["path"])
        key = str(mpath)
        if key not in loaded:
            loaded[key] = load_motif_rgba(mpath, svg_target_px=768)
        base_im = loaded[key]
        ow, oh = base_im.size
        target_long = max(16, int(round(float(p["size_frac"]) * ref_dim)))
        if ow >= oh:
            tw, th = target_long, max(8, int(round(target_long * oh / max(1, ow))))
        else:
            th, tw = target_long, max(8, int(round(target_long * ow / max(1, oh))))
        resized = base_im.resize((tw, th), Image.Resampling.LANCZOS)
        _render_single_placement_onto(canvas, resized, p, pw, ph)

    out_im = canvas
    if tile_2x2:
        half_w, half_h = max(128, pw // 2), max(128, ph // 2)
        small = canvas.resize((half_w, half_h), Image.Resampling.LANCZOS)
        tiled = Image.new("RGBA", (half_w * 2, half_h * 2), (0, 0, 0, 0))
        tiled.paste(small, (0, 0))
        tiled.paste(small, (half_w, 0))
        tiled.paste(small, (0, half_h))
        tiled.paste(small, (half_w, half_h))
        out_im = tiled

    buf = io.BytesIO()
    out_im.save(buf, format="PNG")
    b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "preview_url": b64,
        "preview_w": out_im.width,
        "preview_h": out_im.height,
        "canvas_w": pw,
        "canvas_h": ph,
    }


def export_full_resolution(
    plan: Dict,
    placements: List[Dict],
    width_cm: float,
    height_cm: float,
    dpi: int,
    out_dir: Path,
    base_name: str,
    fmt: str = "psd",
    upscale_mode: str = "auto",
    progress_cb=None,
) -> Dict:
    """
    Export production-ready 100-600 DPI textile print file:
    - 'psd': Real multi-layer Adobe Photoshop .PSD/.PSB (Zemin Rengi + Ekose/Doku + Every Motif on its OWN editable layer!)
    - 'png' / 'tif' / 'jpg': Flat print-ready 300 DPI raster with embedded DPI metadata.
    Automatically applies RTX GPU Real-ESRGAN 4x AI Upscaling ONLY to low-res motifs that need enlargement!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    canvas_w = max(128, int(round((width_cm / 2.54) * dpi)))
    canvas_h = max(128, int(round((height_cm / 2.54) * dpi)))
    ref_dim = min(canvas_w, canvas_h)

    if progress_cb:
        progress_cb(f"Tuval hazırlanıyor ({width_cm:.1f}×{height_cm:.1f} cm @ {dpi} DPI = {canvas_w}×{canvas_h} px)...")

    solid_rgba, overlay_im = generate_background_layers(canvas_w, canvas_h, plan)

    upscaled_count = 0
    layers: List[PsdLayerSpec] = []

    if solid_rgba is not None:
        layers.append(
            PsdLayerSpec(
                name="Zemin Rengi",
                left=0,
                top=0,
                width=canvas_w,
                height=canvas_h,
                solid_rgba=solid_rgba,
            )
        )
    if overlay_im is not None:
        bg_name_map = {
            "tartan": "Ekose (Tartan) Deseni",
            "diagonal_plaid": "Çapraz Ekose Deseni",
            "gingham": "Pötikare (Gingham) Deseni",
            "stripes_v": "Dikey Çizgi Deseni",
            "stripes_h": "Yatay Çizgi Deseni",
            "gradient": "Degrade Zemin",
        }
        layers.append(
            PsdLayerSpec(
                name=bg_name_map.get(plan.get("bg_style", ""), "Doku Deseni"),
                image=overlay_im,
                left=0,
                top=0,
            )
        )

    # Flat composite canvas (used for PNG/TIF/JPG AND for fast PSD merged preview)
    flat_canvas = Image.new("RGBA", (canvas_w, canvas_h), solid_rgba if solid_rgba else (0, 0, 0, 0))
    if overlay_im is not None:
        flat_canvas.alpha_composite(overlay_im)

    # Cache prepared motifs per unique source path at max required size (massive 10x speedup for SVGs & repeated motifs!)
    max_req_per_path: Dict[str, int] = {}
    orig_dims: Dict[str, Tuple[int, int]] = {}
    for p in placements:
        sp = str(Path(p["path"]))
        if sp not in orig_dims:
            mp = Path(sp)
            if mp.suffix.lower() == ".svg":
                probe = load_motif_rgba(mp, svg_target_px=256)
                orig_dims[sp] = probe.size
            else:
                with Image.open(mp) as probe_im:
                    orig_dims[sp] = probe_im.size
        req_long = max(24, int(round(float(p["size_frac"]) * ref_dim)))
        max_req_per_path[sp] = max(max_req_per_path.get(sp, 0), req_long)

    master_cache: Dict[str, Tuple[Image.Image, bool]] = {}
    for sp, req_long in max_req_per_path.items():
        mp = Path(sp)
        ow, oh = orig_dims[sp]
        if ow >= oh:
            mw, mh = req_long, max(12, int(round(req_long * oh / max(1, ow))))
        else:
            mh, mw = req_long, max(12, int(round(req_long * ow / max(1, oh))))
        master_cache[sp] = prepare_motif_for_target_size(
            mp, mw, mh, upscale_mode=upscale_mode, progress_cb=progress_cb
        )

    total = len(placements)
    for idx, p in enumerate(placements, start=1):
        mpath = Path(p["path"])
        sp = str(mpath)
        if progress_cb:
            progress_cb(f"Motif yerleştiriliyor ({idx}/{total}): {p['name']}...")

        ow, oh = orig_dims[sp]
        target_long = max(24, int(round(float(p["size_frac"]) * ref_dim)))
        if ow >= oh:
            tw, th = target_long, max(12, int(round(target_long * oh / max(1, ow))))
        else:
            th, tw = target_long, max(12, int(round(target_long * ow / max(1, oh))))

        master_im, was_up = master_cache[sp]
        if was_up:
            upscaled_count += 1
        if master_im.size == (tw, th):
            m_img = master_im
        elif upscale_mode == "no_enlarge" and not p.get("is_svg") and max(tw, th) > max(master_im.size):
            m_img = master_im
        else:
            m_img = master_im.resize((tw, th), Image.Resampling.LANCZOS)

        # Apply flip, rotation, opacity
        cur = m_img
        if p.get("flip_x"):
            cur = cur.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        ang = float(p.get("angle", 0.0))
        if abs(ang) > 0.2:
            cur = cur.rotate(-ang, resample=Image.Resampling.BICUBIC, expand=True)
        op = float(p.get("opacity", 1.0))
        op_byte = int(round(max(0.0, min(1.0, op)) * 255))

        cx = int(round(float(p["x"]) * canvas_w))
        cy = int(round(float(p["y"]) * canvas_h))
        pw, ph = cur.size
        offsets_x = (-canvas_w, 0, canvas_w) if p.get("wrap_x") else (0,)
        offsets_y = (-canvas_h, 0, canvas_h) if p.get("wrap_y") else (0,)

        # Add to flat canvas AND as crisp tight-bbox layer(s) in PSD!
        wrap_idx = 0
        for ox in offsets_x:
            for oy in offsets_y:
                left = cx - pw // 2 + ox
                top = cy - ph // 2 + oy
                if left + pw <= 0 or top + ph <= 0 or left >= canvas_w or top >= canvas_h:
                    continue
                # Crop strictly to canvas bounds for clean Photoshop layer placement
                crop_l = max(0, -left)
                crop_t = max(0, -top)
                crop_r = min(pw, canvas_w - left)
                crop_b = min(ph, canvas_h - top)
                if crop_r <= crop_l or crop_b <= crop_t:
                    continue
                sub = cur.crop((crop_l, crop_t, crop_r, crop_b))
                dest_x = max(0, left)
                dest_y = max(0, top)
                if op < 0.99:
                    sub_a = sub.getchannel("A").point(lambda v: int(v * op))
                    sub_flat = sub.copy()
                    sub_flat.putalpha(sub_a)
                    flat_canvas.alpha_composite(sub_flat, dest=(dest_x, dest_y))
                else:
                    flat_canvas.alpha_composite(sub, dest=(dest_x, dest_y))

                if fmt == "psd":
                    suffix = "" if wrap_idx == 0 else f" (Tekrar {wrap_idx})"
                    tag = " [AI 4x]" if was_up else ""
                    layers.append(
                        PsdLayerSpec(
                            name=f"{idx:02d}_{p['name']}{tag}{suffix}",
                            image=sub,
                            left=dest_x,
                            top=dest_y,
                            opacity=op_byte,
                        )
                    )
                    wrap_idx += 1

    safe_stem = "".join(c if (c.isalnum() or c in " -_") else "_" for c in base_name).strip() or "Desen_AI"
    dim_tag = f"{int(round(width_cm))}x{int(round(height_cm))}cm_{dpi}dpi"

    if fmt == "psd":
        if progress_cb:
            progress_cb(f"Katmanlı Adobe Photoshop dosyası yazılıyor ({len(layers)} katman)...")
        target_path = out_dir / f"{safe_stem}_{dim_tag}.psd"
        comp_bg = Image.new("RGB", (canvas_w, canvas_h), solid_rgba[:3] if solid_rgba else (255, 255, 255))
        comp_bg.paste(flat_canvas, (0, 0), flat_canvas.getchannel("A"))
        written = write_psd_or_psb(
            out_path=str(target_path),
            width=canvas_w,
            height=canvas_h,
            dpi=float(dpi),
            layers=layers,
            composite_rgb=comp_bg,
        )
        return {
            "ok": True,
            "path": str(written),
            "format": written.suffix.lstrip(".").upper(),
            "width_px": canvas_w,
            "height_px": canvas_h,
            "dpi": dpi,
            "layer_count": len(layers),
            "ai_upscaled_count": upscaled_count,
            "size_mb": round(written.stat().st_size / 1e6, 2),
        }

    ext = fmt.lower().lstrip(".")
    target_path = out_dir / f"{safe_stem}_{dim_tag}.{ext}"
    if progress_cb:
        progress_cb(f"{ext.upper()} dosyası kaydediliyor...")
    if ext == "jpg":
        bg_rgb = Image.new("RGB", (canvas_w, canvas_h), solid_rgba[:3] if solid_rgba else (255, 255, 255))
        bg_rgb.paste(flat_canvas, (0, 0), flat_canvas.getchannel("A"))
        bg_rgb.save(target_path, format="JPEG", quality=96, subsampling=0, dpi=(dpi, dpi))
    elif ext in ("tif", "tiff"):
        flat_canvas.save(target_path, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
    else:
        flat_canvas.save(target_path, format="PNG", dpi=(dpi, dpi))

    return {
        "ok": True,
        "path": str(target_path),
        "format": ext.upper(),
        "width_px": canvas_w,
        "height_px": canvas_h,
        "dpi": dpi,
        "layer_count": 1,
        "ai_upscaled_count": upscaled_count,
        "size_mb": round(target_path.stat().st_size / 1e6, 2),
    }
