# -*- coding: utf-8 -*-
"""
Desen AI Studio v2.0 — Pro Textile Studio Modules (inspired by open-source GitHub tools):
1. Shade-Preserving CIE-LAB Colorway Remapper (inspired by pyyupsk/repalette)
2. Real-Time Shaded Fabric Drape & T-Shirt Mockup Previewer (inspired by hashirjutt13/pattern-lab)
3. Perceptual CIE-LAB K-Means Textile Color Separation -> Multi-Layer .PSD (inspired by CactusQuill/ImageLayerDecomposer)
"""
from __future__ import annotations

import base64
import io
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from psd_writer import PsdLayerSpec, write_psd_or_psb

COLORWAY_PRESETS: List[Dict] = [
    {"id": "original", "name": "Orijinal", "bg": None, "bg2": None, "accent": None, "motif_tint": None},
    {"id": "bordo_krem", "name": "Bordo & Krem", "bg": "#F6F1E7", "bg2": "#5E1624", "accent": "#B51E2B", "motif_tint": "#5E1624"},
    {"id": "lacivert_altin", "name": "Lacivert & Altın", "bg": "#13203D", "bg2": "#1E3563", "accent": "#D4AF37", "motif_tint": "#E2BF59"},
    {"id": "siyah_beyaz", "name": "Siyah & Beyaz", "bg": "#FAFAFA", "bg2": "#1A1C22", "accent": "#4A4E59", "motif_tint": "#15171C"},
    {"id": "gece_krem", "name": "Antrasit & Ekru", "bg": "#1B1E26", "bg2": "#2C313F", "accent": "#D6C4A5", "motif_tint": "#F2EAD9"},
    {"id": "zumrut_bej", "name": "Zümrüt & Bej", "bg": "#EDE3D2", "bg2": "#134E3E", "accent": "#C79627", "motif_tint": "#134E3E"},
    {"id": "pudra_vizon", "name": "Pudra & Vizon", "bg": "#F4E5E9", "bg2": "#8C6D6B", "accent": "#C97A8F", "motif_tint": "#6B424E"},
]


def _hex_to_rgb(hx) -> Tuple[int, int, int]:
    if isinstance(hx, (list, tuple)) and len(hx) >= 3:
        return (int(hx[0]), int(hx[1]), int(hx[2]))
    hx = str(hx or "#000000").strip().lstrip("#")
    if len(hx) == 3:
        hx = "".join(c * 2 for c in hx)
    if len(hx) != 6:
        return (20, 20, 20)
    return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))


def apply_shade_preserving_tint(im: Image.Image, target_hex: Optional[str]) -> Image.Image:
    """
    Recolor a transparent RGBA motif toward `target_hex` in perceptual CIE-LAB space while preserving
    all internal highlights, shadows, engraving lines, and crisp alpha anti-aliasing!
    """
    if not target_hex:
        return im
    rgba = np.array(im.convert("RGBA"))
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]
    if np.max(alpha) < 5:
        return im

    # Target color in LAB
    tr, tg, tb = _hex_to_rgb(target_hex)
    t_lab = cv2.cvtColor(np.array([[[tr, tg, tb]]], dtype=np.uint8), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)

    # Source luminance preserves shading detail
    src_lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    src_l = src_lab[:, :, 0]
    fg_mask = alpha > 40
    if not np.any(fg_mask):
        return im

    # Map source darkest-to-lightest smoothly onto target color's tone range
    fg_l = src_l[fg_mask]
    p5, p95 = float(np.percentile(fg_l, 5)), float(np.percentile(fg_l, 95))
    span = max(18.0, p95 - p5)
    norm_l = np.clip((src_l - p5) / span, 0.0, 1.0)

    # If motif is mostly monochrome lineart (small spread), map dark strokes directly to target L!
    if (p95 - p5) < 55.0:
        new_l = np.clip(t_lab[0] + (norm_l - 0.35) * 35.0, 6.0, 248.0)
    else:
        # Multi-tone motif: blend toward target L keeping rich highlights/shadows
        new_l = np.clip(t_lab[0] * (0.45 + 0.85 * norm_l), 8.0, 250.0)

    out_lab = np.empty_like(src_lab)
    out_lab[:, :, 0] = new_l
    out_lab[:, :, 1] = t_lab[1]
    out_lab[:, :, 2] = t_lab[2]

    out_rgb = cv2.cvtColor(np.clip(out_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    out_rgba = np.dstack([out_rgb, alpha])
    return Image.fromarray(out_rgba, mode="RGBA")


def render_fabric_mockup(
    tile_rgba: Image.Image,
    width_cm: float,
    height_cm: float,
    mode: str = "fabric",
) -> Dict:
    """
    Generate a studio-lit 3D-shaded Textile Fabric Drape OR T-Shirt Garment Mockup preview
    using realistic displacement wave + soft fabric fold lighting so the designer sees real scale!
    """
    out_w, out_h = 920, 920
    # Tile pattern across a ~120cm virtual fabric bolt so real cm scale is immediately readable!
    reps_x = max(2, min(6, int(round(120.0 / max(15.0, width_cm)))))
    reps_y = max(2, min(6, int(round(120.0 / max(15.0, height_cm)))))
    tw = max(140, out_w // reps_x)
    th = max(140, int(round(tw * (height_cm / max(1.0, width_cm)))))
    small_tile = tile_rgba.resize((tw, th), Image.Resampling.LANCZOS)

    # Create tiled surface slightly larger than output for wave displacement
    pad = 40
    surf_w, surf_h = out_w + pad * 2, out_h + pad * 2
    surf = Image.new("RGBA", (surf_w, surf_h), (242, 240, 236, 255))
    for y in range(0, surf_h, th):
        for x in range(0, surf_w, tw):
            surf.alpha_composite(small_tile, dest=(x, y))

    surf_rgb = np.array(surf.convert("RGB"), dtype=np.float32)

    # Realistic soft cloth drape wave displacement + directional studio lighting
    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    nx = xx / out_w
    ny = yy / out_h
    wave = (
        np.sin(nx * math.pi * 4.4 + ny * 1.15) * 0.55
        + np.sin(nx * math.pi * 8.2 - ny * 1.8) * 0.25
        + np.cos(ny * math.pi * 2.5 + nx * 1.4) * 0.20
    )
    dx = (wave * 11.0).astype(np.float32)
    dy = (np.cos(nx * math.pi * 4.4 + ny * 1.15) * 5.0).astype(np.float32)

    map_x = (xx + pad + dx).astype(np.float32)
    map_y = (yy + pad + dy).astype(np.float32)
    warped = cv2.remap(surf_rgb, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # Compute slope-based studio shading (highlights on fold crests, soft shadow in troughs)
    slope = np.gradient(wave, axis=1)
    light = 1.0 + np.clip(slope * 26.0, -0.22, 0.16) - (0.04 * (1.0 - wave) * 0.5)
    # Subtle woven fabric grain
    grain = (((xx.astype(np.int32) + yy.astype(np.int32)) % 3 == 0).astype(np.float32) - 0.5) * 0.025
    shaded = np.clip(warped * (light + grain)[..., None], 0, 255).astype(np.uint8)

    if mode == "tshirt":
        # Studio dark backdrop + crisp tailored T-shirt garment silhouette with collar shading!
        bg = np.full((out_h, out_w, 3), (22, 26, 36), dtype=np.uint8)
        # Radial studio vignette
        dist_c = np.hypot((nx - 0.5) * 1.6, (ny - 0.45) * 1.4)
        vig = np.clip(1.25 - dist_c * 0.55, 0.65, 1.15)
        bg = np.clip(bg.astype(np.float32) * vig[..., None], 0, 255).astype(np.uint8)

        # Build crisp T-shirt polygon mask
        mask_im = Image.new("L", (out_w, out_h), 0)
        d = ImageDraw.Draw(mask_im)
        shirt_poly = [
            (364, 95), (556, 95),               # Clean collar top before cutout
            (680, 130), (855, 290), (775, 420), # Right shoulder & sleeve
            (690, 355), (695, 845),             # Right torso
            (225, 845), (230, 355),             # Hem & left torso
            (145, 420), (65, 290), (240, 130),  # Left sleeve & shoulder
        ]
        d.polygon(shirt_poly, fill=255)
        # Smooth crew neckline cutout (zero sliver)
        d.ellipse([362, 42, 558, 154], fill=0)
        m_arr = cv2.GaussianBlur(np.array(mask_im), (5, 5), 1.2).astype(np.float32) / 255.0

        # Add soft drop shadow & inner collar rim
        shadow_m = cv2.GaussianBlur(np.array(mask_im), (45, 45), 16.0).astype(np.float32) / 255.0
        bg = np.clip(bg.astype(np.float32) * (1.0 - shadow_m[..., None] * 0.55), 0, 255).astype(np.uint8)

        # Edge darkening along shirt sides for 3D cylindrical torso volume
        torso_shade = 1.0 - np.clip(np.abs(nx - 0.5) * 0.48, 0.0, 0.24)
        shirt_lit = np.clip(shaded.astype(np.float32) * torso_shade[..., None], 0, 255)
        comp = np.clip(shirt_lit * m_arr[..., None] + bg.astype(np.float32) * (1.0 - m_arr[..., None]), 0, 255).astype(np.uint8)
        out_im = Image.fromarray(comp, mode="RGB")
        # Draw crisp subtle collar rib stitching
        od = ImageDraw.Draw(out_im)
        od.arc([362, 42, 558, 154], start=14, end=166, fill=(75, 84, 102), width=5)
    else:
        out_im = Image.fromarray(shaded, mode="RGB")

    buf = io.BytesIO()
    out_im.save(buf, format="JPEG", quality=92)
    b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return {"preview_url": b64, "preview_w": out_w, "preview_h": out_h}


def export_color_separated_psd(
    flat_rgba: Image.Image,
    width_cm: float,
    height_cm: float,
    dpi: int,
    out_dir: Path,
    base_name: str,
    num_colors: int = 6,
    progress_cb=None,
) -> Dict:
    """
    Perceptual CIE-LAB K-Means Textile Color Separation (inspired by CactusQuill/ImageLayerDecomposer).
    Splits the finished 300 DPI print cleanly into N individual spot-color transparent Photoshop layers
    ready for rotary / screen / empirme printing!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    num_colors = max(2, min(12, int(num_colors)))
    canvas_w, canvas_h = flat_rgba.size

    if progress_cb:
        progress_cb(f"CIE-LAB Renk Ayrımı hesaplanıyor ({num_colors} renk)...")

    rgba = np.array(flat_rgba.convert("RGBA"))
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]

    # Sample up to 60,000 opaque pixels for ultra-fast K-Means in perceptual LAB space
    opaque_mask = alpha > 40
    ys, xs = np.nonzero(opaque_mask)
    if len(ys) < num_colors * 4:
        raise RuntimeError("Renk ayrımı için yeterli opak piksel bulunamadı.")

    step = max(1, len(ys) // 60000)
    sample_rgb = rgb[ys[::step], xs[::step]].reshape(-1, 1, 3)
    sample_lab = cv2.cvtColor(sample_rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, _, centers_lab = cv2.kmeans(sample_lab, num_colors, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    # Convert cluster centers back to RGB hex
    centers_rgb = cv2.cvtColor(np.clip(centers_lab, 0, 255).astype(np.uint8).reshape(1, -1, 3), cv2.COLOR_LAB2RGB)[0]

    # Assign every pixel in chunks (low RAM even at 6000x6000!) to nearest LAB center
    if progress_cb:
        progress_cb(f"{num_colors} spot renk katmanı ayrıştırılıyor...")

    labels_full = np.full((canvas_h, canvas_w), -1, dtype=np.int8)
    chunk_h = 512
    for y0 in range(0, canvas_h, chunk_h):
        y1 = min(canvas_h, y0 + chunk_h)
        chunk_lab = cv2.cvtColor(rgb[y0:y1], cv2.COLOR_RGB2LAB).astype(np.float32)
        # Squared Euclidean distance in LAB: (H, W, K)
        diff = chunk_lab[:, :, None, :] - centers_lab[None, None, :, :]
        dist2 = np.sum(diff * diff, axis=3)
        nearest = np.argmin(dist2, axis=2).astype(np.int8)
        nearest[alpha[y0:y1] <= 40] = -1
        labels_full[y0:y1] = nearest

    # Sort color layers by coverage area descending (largest = ground color at bottom of Photoshop stack!)
    counts = [(int(np.sum(labels_full == k)), k) for k in range(num_colors)]
    counts.sort(reverse=True)

    layers: List[PsdLayerSpec] = []
    palette_info: List[Dict] = []
    for order_i, (cnt, k) in enumerate(counts, start=1):
        if cnt == 0:
            continue
        cr, cg, cb = [int(v) for v in centers_rgb[k]]
        hx = f"#{cr:02X}{cg:02X}{cb:02X}"
        pct = round(cnt / max(1, canvas_w * canvas_h) * 100.0, 1)
        palette_info.append({"hex": hx, "percent": pct})

        m = labels_full == k
        # Tight bounding box for lean PSD size
        my, mx = np.nonzero(m)
        y0, y1 = int(my.min()), int(my.max()) + 1
        x0, x1 = int(mx.min()), int(mx.max()) + 1
        sub_m = m[y0:y1, x0:x1]
        sub_a = np.where(sub_m, alpha[y0:y1, x0:x1], 0).astype(np.uint8)
        layer_arr = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.uint8)
        layer_arr[:, :, 0] = cr
        layer_arr[:, :, 1] = cg
        layer_arr[:, :, 2] = cb
        layer_arr[:, :, 3] = sub_a

        layers.append(
            PsdLayerSpec(
                name=f"Renk_{order_i:02d}_{hx} ({pct}%)",
                image=Image.fromarray(layer_arr, mode="RGBA"),
                left=x0,
                top=y0,
            )
        )

    safe_stem = "".join(c if (c.isalnum() or c in " -_") else "_" for c in base_name).strip() or "Desen_AI"
    target_path = out_dir / f"{safe_stem}_{int(round(width_cm))}x{int(round(height_cm))}cm_{dpi}dpi_{len(layers)}Renk_Ayrim.psd"
    if progress_cb:
        progress_cb(f"Renk Ayrımı .PSD yazılıyor ({len(layers)} spot renk katmanı)...")

    comp_rgb = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    comp_rgb.paste(flat_rgba, (0, 0), flat_rgba.getchannel("A"))
    written = write_psd_or_psb(
        out_path=str(target_path),
        width=canvas_w,
        height=canvas_h,
        dpi=float(dpi),
        layers=layers,
        composite_rgb=comp_rgb,
    )
    return {
        "ok": True,
        "path": str(written),
        "format": f"RENK AYRIMI PSD ({len(layers)} Renk)",
        "width_px": canvas_w,
        "height_px": canvas_h,
        "dpi": dpi,
        "layer_count": len(layers),
        "ai_upscaled_count": 0,
        "palette": palette_info,
        "size_mb": round(written.stat().st_size / 1e6, 2),
    }
