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
from pro_tools import apply_shade_preserving_tint, export_color_separated_psd, render_fabric_mockup
from upscale_engine import load_motif_rgba, prepare_motif_for_target_size

Image.MAX_IMAGE_PIXELS = None


def _hex_to_rgba(hx, alpha: int = 255) -> Tuple[int, int, int, int]:
    if isinstance(hx, (list, tuple)) and len(hx) >= 3:
        return (int(hx[0]), int(hx[1]), int(hx[2]), alpha)
    hx = str(hx or "#F6F3EC").strip().lstrip("#")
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


def _build_alpha_mask_cache(motifs: List[Dict]) -> Dict[str, np.ndarray]:
    """Load compact binary alpha masks (max 220px) for exact pixel-accurate non-overlapping collision checks."""
    masks: Dict[str, np.ndarray] = {}
    for m in motifs:
        sp = str(Path(m["path"]))
        if sp in masks:
            continue
        p = Path(sp)
        if p.is_file():
            im = load_motif_rgba(p, svg_target_px=256)
            im.thumbnail((220, 220), Image.Resampling.LANCZOS)
            a = np.array(im.getchannel("A"))
            masks[sp] = (a > 20).astype(np.uint8)
        else:
            # Fallback solid bbox mask for unit tests with virtual paths
            ow, oh = max(16, int(m.get("width", 100))), max(16, int(m.get("height", 100)))
            sc = 120.0 / max(ow, oh)
            masks[sp] = np.ones((max(8, int(round(oh * sc))), max(8, int(round(ow * sc)))), dtype=np.uint8)
    return masks


def _rotated_footprint_mask(base_mask: np.ndarray, tw: int, th: int, angle: float, flip_x: bool) -> np.ndarray:
    """Return exact rotated & scaled binary uint8 mask of a motif on the collision grid."""
    tw = max(4, int(round(tw)))
    th = max(4, int(round(th)))
    m = cv2.resize(base_mask, (tw, th), interpolation=cv2.INTER_LINEAR)
    m = (m > 0).astype(np.uint8)
    if flip_x:
        m = np.fliplr(m)
    if abs(angle) > 0.2:
        pil_m = Image.fromarray(m * 255).rotate(-angle, resample=Image.Resampling.NEAREST, expand=True)
        m = (np.array(pil_m) > 127).astype(np.uint8)
    return m


def _check_and_stamp_mask(
    forbidden_grid: np.ndarray,
    exact_grid: np.ndarray,
    cand_mask: np.ndarray,
    cx: int,
    cy: int,
    wrap_x: bool,
    wrap_y: bool,
    gap_kernel: Optional[np.ndarray],
    commit: bool = False,
) -> bool:
    """
    Exact pixel-level collision test (with toroidal seamless edge wrapping).
    Returns True ONLY if candidate fits with ZERO overlap and >= gap_cm clearance from every already-placed motif.
    """
    gh, gw = forbidden_grid.shape
    mh, mw = cand_mask.shape
    offsets_x = (-gw, 0, gw) if wrap_x else (0,)
    offsets_y = (-gh, 0, gh) if wrap_y else (0,)

    slices = []
    for ox in offsets_x:
        for oy in offsets_y:
            left = cx - mw // 2 + ox
            top = cy - mh // 2 + oy
            if not wrap_x and (left < 0 or left + mw > gw):
                return False
            if not wrap_y and (top < 0 or top + mh > gh):
                return False
            x0, y0 = max(0, left), max(0, top)
            x1, y1 = min(gw, left + mw), min(gh, top + mh)
            if x1 <= x0 or y1 <= y0:
                continue
            mx0, my0 = x0 - left, y0 - top
            mx1, my1 = mx0 + (x1 - x0), my0 + (y1 - y0)
            sub_m = cand_mask[my0:my1, mx0:mx1]
            if np.any(forbidden_grid[y0:y1, x0:x1] & sub_m):
                return False
            slices.append((y0, y1, x0, x1, sub_m))

    if not slices:
        return False

    if commit:
        pad_r = (gap_kernel.shape[0] // 2) if gap_kernel is not None else 0
        if gap_kernel is not None and pad_r > 0:
            padded = np.pad(cand_mask, pad_r, mode="constant", constant_values=0)
            dilated = cv2.dilate(padded, gap_kernel, iterations=1)
        else:
            dilated = cand_mask
        dh, dw = dilated.shape

        for y0, y1, x0, x1, sub_m in slices:
            exact_grid[y0:y1, x0:x1] |= sub_m

        for ox in offsets_x:
            for oy in offsets_y:
                left = cx - dw // 2 + ox
                top = cy - dh // 2 + oy
                x0, y0 = max(0, left), max(0, top)
                x1, y1 = min(gw, left + dw), min(gh, top + dh)
                if x1 <= x0 or y1 <= y0:
                    continue
                mx0, my0 = x0 - left, y0 - top
                mx1, my1 = mx0 + (x1 - x0), my0 + (y1 - y0)
                forbidden_grid[y0:y1, x0:x1] |= dilated[my0:my1, mx0:mx1]

    return True


def generate_placements(
    motifs: List[Dict],
    plan: Dict,
    width_cm: float,
    height_cm: float,
    dpi: int,
    seed: Optional[int] = None,
    upscale_mode: str = "auto",
    gap_cm: float = 1.5,
    global_motif_cm: float = 0.0,
    no_overlap: bool = True,
) -> List[Dict]:
    """
    Generate balanced, strictly NON-OVERLAPPING motif placement list in normalized [0..1] canvas coords.
    Honors exact per-motif `target_cm` (or `global_motif_cm`) and guaranteed minimum `gap_cm` clearance
    between ALL motif pixel silhouettes (including across seamless 4-edge tile wraps!).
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

    gap_cm = max(0.0, float(gap_cm))
    global_motif_cm = max(0.0, float(global_motif_cm))

    canvas_w_px = max(256, int(round((width_cm / 2.54) * dpi)))
    canvas_h_px = max(256, int(round((height_cm / 2.54) * dpi)))
    ref_dim_px = min(canvas_w_px, canvas_h_px)
    ref_cm = min(width_cm, height_cm)

    # Pixel-accurate collision occupancy grid (~520px on longest side -> ~10 px/cm precision!)
    grid_max = 520
    if width_cm >= height_cm:
        gw = grid_max
        gh = max(128, int(round(grid_max * (height_cm / max(1.0, width_cm)))))
    else:
        gh = grid_max
        gw = max(128, int(round(grid_max * (width_cm / max(1.0, height_cm)))))
    grid_ref = min(gw, gh)
    px_per_cm_grid = gw / max(1.0, width_cm)

    # Safety minimum 2px clearance even if gap_cm == 0 so PNGs NEVER touch when no_overlap=True!
    gap_px_grid = max(2 if no_overlap else 0, int(round(gap_cm * px_per_cm_grid)))
    gap_kernel = (
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap_px_grid * 2 + 1, gap_px_grid * 2 + 1))
        if (no_overlap and gap_px_grid > 0)
        else None
    )

    forbidden_grid = np.zeros((gh, gw), dtype=np.uint8)
    exact_grid = np.zeros((gh, gw), dtype=np.uint8)
    alpha_masks = _build_alpha_mask_cache(motifs)

    text_motifs = [m for m in motifs if m.get("role") == "text"]
    graphic_motifs = [m for m in motifs if m.get("role") != "text"]
    if not graphic_motifs:
        graphic_motifs = list(motifs)

    angle_counter: Dict[str, int] = {}

    def pick_angle(m: Dict) -> float:
        mid = m["id"]
        idx_c = angle_counter.get(mid, 0)
        angle_counter[mid] = idx_c + 1
        is_text = m.get("role") == "text"

        if rot_mode == "upright":
            return 0.0 if is_text else round(rng.uniform(-6.0, 6.0), 1)
        if rot_mode in ("two_way", "two_way_mirror"):
            base = 0.0 if (idx_c % 2 == 0) else 180.0
            jitter = rng.uniform(-7.0, 7.0) if is_text else rng.uniform(-14.0, 14.0)
            return round((base + jitter) % 360.0, 1)
        if rot_mode == "four_way":
            base = (idx_c % 4) * 90.0
            jitter = rng.uniform(-5.0, 5.0) if is_text else rng.uniform(-10.0, 10.0)
            return round((base + jitter) % 360.0, 1)
        if rot_mode == "full360":
            return round(rng.uniform(0.0, 360.0), 1)
        if is_text:
            return round(rng.uniform(-9.0, 9.0), 1)
        return round(rng.uniform(-32.0, 32.0), 1)

    def pick_flip(m: Dict, default_prob: float = 0.4) -> bool:
        if m.get("role") == "text":
            return False
        if rot_mode == "two_way_mirror":
            return (angle_counter.get(m["id"], 0) % 2 == 1)
        if rot_mode == "upright":
            return False
        return rng.random() < default_prob

    def resolve_size_frac(m: Dict, fallback_frac: float) -> float:
        explicit_cm = float(m.get("target_cm") or 0.0)
        if explicit_cm <= 0.0 and global_motif_cm > 0.0:
            explicit_cm = global_motif_cm
        if explicit_cm > 0.0:
            sf = explicit_cm / max(1.0, ref_cm)
        else:
            sf = fallback_frac
        if upscale_mode == "no_enlarge" and not m.get("is_svg"):
            max_native = max(m["width"], m["height"]) / max(1.0, float(ref_dim_px))
            sf = min(sf, max_native)
        return max(0.03, min(0.88, sf))

    placements: List[Dict] = []

    def try_place_item(
        m: Dict,
        x: float,
        y: float,
        fallback_frac: float,
        angle: float,
        wrap_x: bool,
        wrap_y: bool,
        flip_x: bool = False,
        jitter_radius: float = 0.0,
        max_tries: int = 1,
    ) -> bool:
        sf = resolve_size_frac(m, fallback_frac)
        sp = str(Path(m["path"]))
        bmask = alpha_masks[sp]
        ow, oh = m["width"], m["height"]
        long_g = max(6, int(round(sf * grid_ref)))
        if ow >= oh:
            tw_g, th_g = long_g, max(4, int(round(long_g * oh / max(1, ow))))
        else:
            th_g, tw_g = long_g, max(4, int(round(long_g * ow / max(1, oh))))

        rot_m = _rotated_footprint_mask(bmask, tw_g, th_g, angle, flip_x)

        for attempt in range(max_tries):
            if attempt == 0:
                cx_n, cy_n = x, y
            else:
                cx_n = x + rng.uniform(-jitter_radius, jitter_radius)
                cy_n = y + rng.uniform(-jitter_radius, jitter_radius)
                cx_n = (cx_n % 1.0) if wrap_x else min(0.95, max(0.05, cx_n))
                cy_n = (cy_n % 1.0) if wrap_y else min(0.95, max(0.05, cy_n))

            cx_g = int(round(cx_n * gw))
            cy_g = int(round(cy_n * gh))

            if (not no_overlap) or _check_and_stamp_mask(
                forbidden_grid, exact_grid, rot_m, cx_g, cy_g, wrap_x, wrap_y, gap_kernel, commit=True
            ):
                placements.append({
                    "id": uuid.uuid4().hex[:10],
                    "motif_id": m["id"],
                    "name": m["stem"],
                    "path": m["path"],
                    "role": m.get("role", "graphic"),
                    "is_svg": bool(m.get("is_svg", False)),
                    "x": round(float(cx_n), 4),
                    "y": round(float(cy_n), 4),
                    "size_frac": round(float(sf), 4),
                    "size_cm": round(float(sf * ref_cm), 2),
                    "angle": round(float(angle), 1),
                    "opacity": 1.0,
                    "flip_x": bool(flip_x),
                    "wrap_x": bool(wrap_x),
                    "wrap_y": bool(wrap_y),
                })
                return True
        return False

    # --- MODE 1: PLACEMENT T-SHIRT / SINGLE HERO GRAPHIC ---
    if layout == "placement_tshirt":
        if text_motifs:
            tm = text_motifs[0]
            try_place_item(tm, 0.50, 0.50, 0.66 * scale_mult, 0.0, False, False, False, 0.04, 15)
            n_ring = max(6, min(14, len(graphic_motifs) * (3 if density == "high" else (2 if density == "medium" else 1))))
            top_n = n_ring // 2
            bot_n = n_ring - top_n
            for row_idx, (cnt, y_center) in enumerate(((top_n, 0.24), (bot_n, 0.76))):
                for j in range(cnt):
                    m = graphic_motifs[(row_idx * top_n + j) % len(graphic_motifs)]
                    px = 0.18 + 0.64 * ((j + 0.5) / max(1, cnt))
                    py = y_center
                    try_place_item(m, px, py, rng.uniform(0.16, 0.23) * scale_mult, pick_angle(m), False, False, pick_flip(m, 0.35), 0.12, 35)
            if placements:
                txt_items = [p for p in placements if p["role"] == "text"]
                other_items = [p for p in placements if p["role"] != "text"]
                placements = other_items + txt_items
        else:
            hero = graphic_motifs[0]
            try_place_item(hero, 0.50, 0.48, 0.42 * scale_mult, rng.uniform(-10, 10), False, False, False, 0.05, 10)
            count = 12 if density == "high" else (8 if density == "medium" else 5)
            for i in range(count):
                m = graphic_motifs[(i + 1) % len(graphic_motifs)]
                theta = (2.0 * math.pi * i / count) + rng.uniform(-0.2, 0.2)
                px = min(0.85, max(0.15, 0.50 + math.cos(theta) * 0.30))
                py = min(0.85, max(0.15, 0.48 + math.sin(theta) * 0.30))
                try_place_item(m, px, py, rng.uniform(0.16, 0.25) * scale_mult, pick_angle(m), False, False, pick_flip(m, 0.4), 0.14, 40)
        return placements

    # --- MODE 2: PLACEMENT SHORTS ---
    if layout == "placement_shorts":
        count = 12 if density == "high" else (8 if density == "medium" else 5)
        for i in range(count):
            m = motifs[i % len(motifs)]
            try_place_item(
                m, rng.uniform(0.16, 0.84), rng.uniform(0.42, 0.86),
                rng.uniform(0.15, 0.23) * scale_mult, pick_angle(m), False, False, pick_flip(m, 0.4), 0.25, 55,
            )
        return placements

    # --- MODE 3: BORDER BOTTOM / BOTH (Etek Ucu — horizontal seamless + zero overlap!) ---
    if layout in ("border_bottom", "border_both"):
        bands = [
            (0.84, 0.93, 0.20, 0.26, 7 if density == "high" else 5),
            (0.65, 0.78, 0.15, 0.20, 6 if density == "high" else 4),
            (0.44, 0.60, 0.11, 0.15, 4 if density == "high" else 3),
        ]
        if layout == "border_both":
            bands.extend([(0.07, 0.16, 0.18, 0.24, 5), (0.22, 0.34, 0.13, 0.18, 3)])
        idx = 0
        for y_min, y_max, s_min, s_max, n_row in bands:
            step = 1.0 / max(1, n_row)
            for j in range(n_row):
                m = motifs[idx % len(motifs)]
                idx += 1
                px = (j * step + rng.uniform(0.2, 0.8) * step) % 1.0
                py = rng.uniform(y_min, y_max)
                try_place_item(m, px, py, rng.uniform(s_min, s_max) * scale_mult, pick_angle(m), True, False, pick_flip(m, 0.4), 0.14, 45)
        return placements

    # --- MODE 3.5: LUXURY ZİNCİRLEME (STEPPED DIAGONAL / DIAMOND / STRIPE CHAINS — 100% SEAMLESS!) ---
    if layout in ("chain_diagonal", "chain_diamond", "chain_stripe"):
        # Identify Chain-Link motifs vs Hero motifs cleanly (explicit role='chain', filename hint, or automatic split)
        chain_kw = ("zincir", "chain", "grek", "greek", "key", "link", "halka", "kafes", "border", "bordur")
        explicit_chains = [m for m in motifs if m.get("role") == "chain"]
        if not explicit_chains and len(motifs) >= 2:
            explicit_chains = [m for m in motifs if any(k in m["stem"].lower() for k in chain_kw)]
        if explicit_chains:
            chain_motifs = explicit_chains
            hero_motifs = [m for m in motifs if m not in chain_motifs]
        elif len(motifs) >= 2:
            # Auto-assign: 2nd motif (often key/link) as chain, 1st (and rest) as hero nestled inside!
            chain_motifs = [motifs[1]]
            hero_motifs = [motifs[0]] + motifs[2:]
        else:
            chain_motifs = list(motifs)
            hero_motifs = []

        # Default crisp upright stepped chain (just like Versace Greek-Key diagonal stairs!) unless user picked a specific rotation
        chain_rot_default = (rot_mode == "natural")

        def chain_angle(m: Dict) -> float:
            if chain_rot_default:
                return 0.0
            return pick_angle(m)

        def hero_angle(m: Dict) -> float:
            if chain_rot_default:
                return 0.0
            return pick_angle(m)

        has_explicit_cm = global_motif_cm > 0 or any(float(m.get("target_cm") or 0) > 0 for m in motifs)

        if layout == "chain_diagonal":
            # Stepped diagonal chains (bottom-left -> top-right) + staggered heroes nestled cleanly between chains!
            # Perpendicular distance between adjacent bands = 1 / (n_bands * sqrt(2)).
            gap_frac = gap_cm / max(1.0, ref_cm)
            if has_explicit_cm:
                c_cm = float(chain_motifs[0].get("target_cm") or global_motif_cm or (ref_cm * 0.105))
                h_cm = float(hero_motifs[0].get("target_cm") or global_motif_cm or (ref_cm * 0.145)) if hero_motifs else c_cm
                perp_need = c_cm + (h_cm if hero_motifs else 0.0) + max(0.5, gap_cm) * 2.2
                # width_cm / (n_bands * sqrt(2)) >= perp_need
                n_bands = max(1, min(5, int(width_cm / max(2.0, perp_need * 1.42))))
                diag_len_cm = math.hypot(width_cm, height_cm)
                link_step_cm = max(1.0, c_cm * 1.18 + min(gap_cm * 0.6, c_cm * 0.4))
                m_steps = max(4, min(18, int(round(diag_len_cm / link_step_cm))))
                c_sf = c_cm / max(1.0, ref_cm)
                h_sf = h_cm / max(1.0, ref_cm)
            else:
                n_bands = 2 if density != "high" else 2
                m_steps = 9 if density == "high" else (8 if density == "medium" else 6)
                corridor = 1.0 / (n_bands * math.sqrt(2.0))  # 0.3535 for 2 bands
                avail = max(0.14, corridor - gap_frac * 2.1)
                c_sf = min(0.125, avail * 0.40) * min(1.12, scale_mult)
                h_sf = min(0.165, avail * 0.54) * min(1.12, scale_mult)

            # 1) Lay down the continuous stepped diagonal chains first!
            c_idx = 0
            for b in range(n_bands):
                x_off = b / n_bands
                for s in range(m_steps):
                    u = s / m_steps
                    px = (u + x_off) % 1.0
                    py = (1.0 - u) % 1.0
                    cm = chain_motifs[c_idx % len(chain_motifs)]
                    c_idx += 1
                    try_place_item(cm, px, py, c_sf, chain_angle(cm), True, True, False, 0.015, 6)

            # 2) Nestle hero motifs cleanly in the open diagonal corridors between chains!
            if hero_motifs:
                # Alternate hero emblems (and optional floating chain accent if >1 hero or luxury rhythm!)
                n_heroes = max(2, min(m_steps // 2, 4 if density != "low" else 3))
                h_idx = 0
                for b in range(n_bands):
                    x_mid = (b + 0.5) / n_bands
                    for k in range(n_heroes):
                        u = (k + (0.25 if b % 2 == 0 else 0.75)) / n_heroes
                        px = (u + x_mid) % 1.0
                        py = (1.0 - u) % 1.0
                        hm = hero_motifs[h_idx % len(hero_motifs)]
                        h_idx += 1
                        try_place_item(hm, px, py, h_sf, hero_angle(hm), True, True, pick_flip(hm, 0.0), 0.04, 24)
            return placements

        if layout == "chain_diamond":
            # Intersecting '/' and '\' diagonal diamond chains (Baklava / Kafes Zincirleme) + Hero inside every diamond!
            gap_frac = gap_cm / max(1.0, ref_cm)
            k_cells = 2
            sub_steps = 4 if density != "low" else 3
            # Distance from diamond center to chain edge is 1 / (2 * k_cells * sqrt(2)) = 0.1767 for k=2
            c_sf = min(0.088, max(0.055, (0.176 - gap_frac) * 0.44)) * min(1.1, scale_mult)
            h_sf = min(0.155, max(0.085, (0.176 - gap_frac) * 0.88)) * min(1.1, scale_mult)

            # 1) Trace seamless '/' and '\' diamond lattice chains FIRST (skipping exact intersection overlap cleanly)
            c_idx = 0
            total_s = k_cells * sub_steps
            for b in range(k_cells):
                for s in range(total_s):
                    u = s / total_s
                    cm = chain_motifs[c_idx % len(chain_motifs)]
                    c_idx += 1
                    try_place_item(cm, (u + b / k_cells) % 1.0, (1.0 - u) % 1.0, c_sf, chain_angle(cm), True, True, False, 0.01, 4)
                    if s % sub_steps != 0:  # Don't duplicate the shared vertex corner
                        cm2 = chain_motifs[c_idx % len(chain_motifs)]
                        c_idx += 1
                        try_place_item(cm2, (u + b / k_cells) % 1.0, u % 1.0, c_sf, chain_angle(cm2), True, True, False, 0.01, 4)

            # 2) Place hero emblem dead-center inside every diamond cell!
            # Diamonds formed by x+y = b/k and x-y = b/k have exact centers at ((c+0.5)/k, r/k) and (c/k, (r+0.5)/k)!
            pocket_pool = hero_motifs if hero_motifs else chain_motifs
            h_idx = 0
            for r in range(k_cells):
                for c in range(k_cells):
                    for px, py in (
                        (((c + 0.5) / k_cells) % 1.0, (r / k_cells) % 1.0),
                        ((c / k_cells) % 1.0, ((r + 0.5) / k_cells) % 1.0),
                    ):
                        hm = pocket_pool[h_idx % len(pocket_pool)]
                        h_idx += 1
                        try_place_item(hm, px, py, h_sf, hero_angle(hm), True, True, False, 0.02, 10)
            return placements

        # chain_stripe: Vertical linked chains with alternating hero columns!
        n_cols = 4 if density == "high" else 3
        n_rows = 8 if density == "high" else 6
        c_sf = (0.11 if density == "high" else 0.135) * scale_mult
        h_sf = (0.16 if density == "high" else 0.19) * scale_mult
        c_idx, h_idx = 0, 0
        pocket_pool = hero_motifs if hero_motifs else chain_motifs
        for c in range(n_cols):
            cx = (c + 0.25) / n_cols
            hx = (c + 0.75) / n_cols
            for r in range(n_rows):
                cm = chain_motifs[c_idx % len(chain_motifs)]
                c_idx += 1
                try_place_item(cm, cx % 1.0, (r + 0.5) / n_rows, c_sf, chain_angle(cm), True, True, False, 0.015, 5)
            for r in range(max(2, n_rows // 2)):
                hm = pocket_pool[h_idx % len(pocket_pool)]
                h_idx += 1
                try_place_item(hm, hx % 1.0, (r + 0.5) / max(2, n_rows // 2), h_sf, hero_angle(hm), True, True, False, 0.03, 12)
        return placements

    # --- MODE 4: SEAMLESS GRID / HALF-DROP / TOSS (100% Zero-Overlap Toroidal!) ---
    if layout == "seamless_grid":
        has_explicit = global_motif_cm > 0 or any(float(m.get("target_cm") or 0) > 0 for m in motifs)
        if has_explicit:
            vals = [float(m.get("target_cm") or global_motif_cm) for m in motifs if float(m.get("target_cm") or global_motif_cm) > 0]
            avg_cm = sum(vals) / max(1, len(vals))
            pitch = avg_cm + max(0.5, gap_cm)
            cols = max(1, min(12, int(width_cm / pitch)))
            rows = max(1, min(12, int(height_cm / pitch)))
            base_sf = avg_cm / max(1.0, ref_cm)
        else:
            cols = 5 if density == "high" else (4 if density == "medium" else 3)
            rows = cols
            base_sf = (0.74 / cols) * scale_mult
        idx = 0
        for r in range(rows):
            for c in range(cols):
                m = motifs[idx % len(motifs)]
                idx += 1
                px = (c + 0.5) / cols
                py = (r + 0.5) / rows
                try_place_item(m, px, py, base_sf, pick_angle(m), True, True, pick_flip(m, 0.0), 0.08, 25)
        return placements

    if layout == "seamless_half_drop":
        has_explicit = global_motif_cm > 0 or any(float(m.get("target_cm") or 0) > 0 for m in motifs)
        if has_explicit:
            vals = [float(m.get("target_cm") or global_motif_cm) for m in motifs if float(m.get("target_cm") or global_motif_cm) > 0]
            avg_cm = sum(vals) / max(1, len(vals))
            pitch = avg_cm + max(0.5, gap_cm)
            cols = max(2, min(12, int(round(width_cm / pitch))))
            rows = max(2, min(12, int(round(height_cm / pitch))))
            base_sf = avg_cm / max(1.0, ref_cm)
        else:
            cols = 5 if density == "high" else (4 if density == "medium" else 3)
            rows = cols
            base_sf = (0.80 / cols) * scale_mult

        idx = 0
        for c in range(cols):
            y_shift = 0.5 / rows if (c % 2 == 1) else 0.0
            for r in range(rows):
                m = motifs[idx % len(motifs)]
                idx += 1
                px = ((c + 0.5) / cols) % 1.0
                py = ((r + 0.5) / rows + y_shift) % 1.0
                sf_try = base_sf if has_explicit else base_sf * rng.uniform(0.86, 1.10)
                try_place_item(m, px, py, sf_try, pick_angle(m), True, True, pick_flip(m, 0.45), 0.12, 45)

        extra_budget = max(6, cols * rows // 2)
        for _ in range(extra_budget):
            m = motifs[idx % len(motifs)]
            idx += 1
            sf_try = base_sf if has_explicit else base_sf * rng.uniform(0.82, 1.04)
            try_place_item(m, rng.random(), rng.random(), sf_try, pick_angle(m), True, True, pick_flip(m, 0.45), 0.45, 70)
        return placements

    # Default: seamless_toss — Strict Pixel-Mask Poisson Dart-Throwing with Guaranteed gap_cm!
    has_explicit = global_motif_cm > 0 or any(float(m.get("target_cm") or 0) > 0 for m in motifs)
    if has_explicit:
        vals = [float(m.get("target_cm") or global_motif_cm) for m in motifs if float(m.get("target_cm") or global_motif_cm) > 0]
        avg_cm = sum(vals) / max(1, len(vals))
        est_cell = (avg_cm + max(0.5, gap_cm)) ** 2
        target_n = max(4, min(90, int((width_cm * height_cm) / max(1.0, est_cell) * 1.15)))
        base_sf = avg_cm / max(1.0, ref_cm)
    else:
        target_n = 28 if density == "high" else (18 if density == "medium" else 11)
        base_sf = (0.18 if density == "high" else (0.22 if density == "medium" else 0.26)) * scale_mult

    misses = 0
    i = 0
    while len(placements) < target_n and misses < 14:
        m = motifs[i % len(motifs)]
        i += 1
        sf_try = base_sf if has_explicit else base_sf * rng.uniform(0.82, 1.16)
        placed = try_place_item(m, rng.random(), rng.random(), sf_try, pick_angle(m), True, True, pick_flip(m, 0.45), 0.50, 90)
        if placed:
            misses = 0
        else:
            misses += 1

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
    view_mode: str = "",
) -> Dict:
    """Fast high-clarity interactive preview (1x1, 2x2 Metraj, Shaded Fabric Drape, or T-Shirt Mockup)."""
    eff_mode = view_mode or ("2x2" if tile_2x2 else "1x1")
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

    motif_tint = plan.get("motif_tint")
    # Load each unique motif once for preview speed
    loaded: Dict[str, Image.Image] = {}
    ref_dim = min(pw, ph)
    for p in placements:
        mpath = Path(p["path"])
        key = str(mpath)
        if key not in loaded:
            base = load_motif_rgba(mpath, svg_target_px=768)
            if motif_tint:
                base = apply_shade_preserving_tint(base, motif_tint)
            loaded[key] = base
        base_im = loaded[key]
        ow, oh = base_im.size
        target_long = max(16, int(round(float(p["size_frac"]) * ref_dim)))
        if ow >= oh:
            tw, th = target_long, max(8, int(round(target_long * oh / max(1, ow))))
        else:
            th, tw = target_long, max(8, int(round(target_long * ow / max(1, oh))))
        resized = base_im.resize((tw, th), Image.Resampling.LANCZOS)
        _render_single_placement_onto(canvas, resized, p, pw, ph)

    if eff_mode in ("fabric", "tshirt"):
        mk = render_fabric_mockup(canvas, width_cm, height_cm, mode=eff_mode)
        return {
            **mk,
            "canvas_w": pw,
            "canvas_h": ph,
            "view_mode": eff_mode,
        }

    out_im = canvas
    if eff_mode == "2x2":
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
        "view_mode": eff_mode,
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
    sep_colors: int = 6,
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

    motif_tint = plan.get("motif_tint")
    master_cache: Dict[str, Tuple[Image.Image, bool]] = {}
    for sp, req_long in max_req_per_path.items():
        mp = Path(sp)
        ow, oh = orig_dims[sp]
        if ow >= oh:
            mw, mh = req_long, max(12, int(round(req_long * oh / max(1, ow))))
        else:
            mh, mw = req_long, max(12, int(round(req_long * ow / max(1, oh))))
        m_im, w_up = prepare_motif_for_target_size(
            mp, mw, mh, upscale_mode=upscale_mode, progress_cb=progress_cb
        )
        if motif_tint:
            m_im = apply_shade_preserving_tint(m_im, motif_tint)
        master_cache[sp] = (m_im, w_up)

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

    if fmt == "colorsep_psd":
        return export_color_separated_psd(
            flat_rgba=flat_canvas,
            width_cm=width_cm,
            height_cm=height_cm,
            dpi=dpi,
            out_dir=out_dir,
            base_name=safe_stem,
            num_colors=sep_colors,
            progress_cb=progress_cb,
        )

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
