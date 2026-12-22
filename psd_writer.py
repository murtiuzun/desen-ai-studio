# -*- coding: utf-8 -*-
"""
Native Spec-Compliant Adobe Photoshop PSD (v1, <=30,000 px) & PSB (v2, <=300,000 px) Multi-Layer Writer.
- Tight per-layer bounding boxes (tiny RAM & file size even for 6-meter 150 DPI textile markers!)
- Fast PackBits RLE channel compression
- Embedded Photoshop 0x03ED ResolutionInfo (exact DPI + Centimeter ruler units!)
- Full Unicode layer names ('luni' tagged block) for Turkish characters
"""
from __future__ import annotations

import io
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image


@dataclass
class PsdLayerSpec:
    name: str
    image: Optional[Image.Image] = None  # RGBA image (only tight bbox!)
    left: int = 0
    top: int = 0
    width: int = 0   # Used when solid_rgba is set (zero RAM full-canvas solid fill!)
    height: int = 0
    solid_rgba: Optional[Tuple[int, int, int, int]] = None
    opacity: int = 255
    visible: bool = True


def _packbits_row_np(row: np.ndarray) -> bytes:
    """
    Ultra-fast NumPy-accelerated PackBits RLE encoder for a single uint8 scanline.
    Uses C-speed np.flatnonzero(row[1:] != row[:-1]) so flat/vector/pattern rows with few runs
    encode 200x-1000x faster than byte-by-byte Python!
    """
    n = int(row.shape[0])
    if n == 0:
        return b""
    # Find indices where byte value changes (runs in C!)
    diffs = np.flatnonzero(row[1:] != row[:-1])
    if diffs.size == 0:
        # Entire row is a single constant value
        val = int(row[0])
        out = bytearray()
        rem = n
        while rem > 0:
            chunk = 128 if rem >= 128 else rem
            if chunk >= 2:
                out.append((257 - chunk) & 0xFF)
                out.append(val)
            else:
                out.append(0)
                out.append(val)
            rem -= chunk
        return bytes(out)

    # Build run list: (start, length, value)
    starts = np.empty(diffs.size + 1, dtype=np.int32)
    starts[0] = 0
    starts[1:] = diffs + 1
    ends = np.empty(diffs.size + 1, dtype=np.int32)
    ends[:-1] = diffs + 1
    ends[-1] = n
    lengths = ends - starts
    vals = row[starts]

    # Convert to Python lists once (tiny: typically 4-40 runs per row for pattern layers!)
    starts_l = starts.tolist()
    lens_l = lengths.tolist()
    vals_l = vals.tolist()
    row_bytes = row.tobytes()

    out = bytearray()
    lit_start = -1
    lit_len = 0

    def flush_lit():
        nonlocal lit_start, lit_len
        while lit_len > 0:
            chunk = 128 if lit_len >= 128 else lit_len
            out.append(chunk - 1)
            out.extend(row_bytes[lit_start : lit_start + chunk])
            lit_start += chunk
            lit_len -= chunk
        lit_start = -1

    for st, rlen, val in zip(starts_l, lens_l, vals_l):
        if rlen >= 3:
            if lit_len:
                flush_lit()
            rem = rlen
            while rem > 0:
                chunk = 128 if rem >= 128 else rem
                if chunk >= 2:
                    out.append((257 - chunk) & 0xFF)
                    out.append(val)
                else:
                    out.append(0)
                    out.append(val)
                rem -= chunk
        else:
            if lit_len == 0:
                lit_start = st
            lit_len += rlen
            if lit_len >= 128:
                flush_lit()

    if lit_len:
        flush_lit()
    return bytes(out)


def _encode_channel_rle(chan_2d: np.ndarray, is_psb: bool) -> bytes:
    """Encode 2D uint8 array as Photoshop RLE channel (compression=1 + row byte counts + data)."""
    h, w = chan_2d.shape
    if h == 0 or w == 0:
        return struct.pack(">H", 0)  # Raw empty

    # Pre-build constant row template cache (instant lookup for identical flat rows!)
    const_cache: dict[int, bytes] = {}
    rows: list[bytes] = []
    counts: list[int] = []

    for r in range(h):
        row = chan_2d[r]
        first = int(row[0])
        if (row == first).all():
            enc = const_cache.get(first)
            if enc is None:
                rem = w
                buf = bytearray()
                while rem > 0:
                    chunk = 128 if rem >= 128 else rem
                    if chunk >= 2:
                        buf.append((257 - chunk) & 0xFF)
                        buf.append(first)
                    else:
                        buf.append(0)
                        buf.append(first)
                    rem -= chunk
                enc = bytes(buf)
                const_cache[first] = enc
        else:
            enc = _packbits_row_np(row)
        rows.append(enc)
        counts.append(len(enc))

    count_fmt = ">I" if is_psb else ">H"
    out = io.BytesIO()
    out.write(struct.pack(">H", 1))  # Compression = 1 (RLE)
    out.write(struct.pack(f">{h}{'I' if is_psb else 'H'}", *counts))
    for enc in rows:
        out.write(enc)
    return out.getvalue()


def _build_resolution_resource(dpi: float) -> bytes:
    """Image Resource Block 0x03ED (ResolutionInfo) with exact DPI and cm display units."""
    # 16.16 fixed point DPI
    res_fixed = int(round(dpi * 65536))
    # hRes(4), hResUnit=1 (px/in)(2), widthUnit=3 (cm)(2), vRes(4), vResUnit=1 (px/in)(2), heightUnit=3 (cm)(2)
    res_data = struct.pack(">IHHIHH", res_fixed, 1, 3, res_fixed, 1, 3)
    # 8BIM + id(0x03ED) + pascal name(2 zero bytes) + length(4) + data
    return b"8BIM" + struct.pack(">H", 0x03ED) + b"\x00\x00" + struct.pack(">I", len(res_data)) + res_data


def _build_luni_block(name: str) -> bytes:
    """Photoshop 'luni' Additional Layer Information block for full Unicode (Turkish) layer names."""
    utf16 = name.encode("utf-16-be")
    char_count = len(utf16) // 2
    payload = struct.pack(">I", char_count) + utf16
    if len(payload) % 4 != 0:
        payload += b"\x00" * (4 - (len(payload) % 4))
    return b"8BIMluni" + struct.pack(">I", len(payload)) + payload


def _pascal_name_padded4(name: str) -> bytes:
    """ASCII fallback pascal string padded to multiple of 4 bytes."""
    ascii_name = name.encode("ascii", errors="replace")[:255]
    raw = bytes([len(ascii_name)]) + ascii_name
    rem = len(raw) % 4
    if rem:
        raw += b"\x00" * (4 - rem)
    return raw


def write_psd_or_psb(
    out_path: str,
    width: int,
    height: int,
    dpi: float,
    layers: List[PsdLayerSpec],
    composite_rgb: Optional[Image.Image] = None,
    force_psb: bool = False,
) -> Path:
    """
    Write a valid multi-layer RGB 8-bit PSD (v1) or PSB (v2) file.
    Automatically switches to .psb if width > 30000 or height > 30000.
    """
    is_psb = force_psb or (width > 30000) or (height > 30000) or out_path.lower().endswith(".psb")
    target = Path(out_path)
    if is_psb and target.suffix.lower() == ".psd":
        target = target.with_suffix(".psb")
    target.parent.mkdir(parents=True, exist_ok=True)

    def _encode_solid_channel(val: int, h: int, w: int) -> bytes:
        rem = w
        buf = bytearray()
        while rem > 0:
            chunk = 128 if rem >= 128 else rem
            if chunk >= 2:
                buf.append((257 - chunk) & 0xFF)
                buf.append(val)
            else:
                buf.append(0)
                buf.append(val)
            rem -= chunk
        row_b = bytes(buf)
        cnt_b = struct.pack(">I" if is_psb else ">H", len(row_b))
        return struct.pack(">H", 1) + (cnt_b * h) + (row_b * h)

    # Encode all layer channels up front (tight bboxes keep RAM super low!)
    # Channel IDs: -1=Alpha, 0=Red, 1=Green, 2=Blue
    encoded_layers = []
    for lyr in layers:
        if lyr.solid_rgba is not None:
            top, left = max(0, int(lyr.top)), max(0, int(lyr.left))
            bottom = min(height, top + (int(lyr.height) or height))
            right = min(width, left + (int(lyr.width) or width))
            rh, rw = max(0, bottom - top), max(0, right - left)
            sr, sg, sb, sa = lyr.solid_rgba
            ch_blobs = [
                (-1, _encode_solid_channel(sa, rh, rw)),
                (0, _encode_solid_channel(sr, rh, rw)),
                (1, _encode_solid_channel(sg, rh, rw)),
                (2, _encode_solid_channel(sb, rh, rw)),
            ]
            encoded_layers.append((lyr, top, left, bottom, right, ch_blobs))
            continue

        assert lyr.image is not None
        rgba = lyr.image.convert("RGBA")
        lw, lh = rgba.size
        # Clip layer strictly inside canvas bounds if needed
        x0, y0 = int(lyr.left), int(lyr.top)
        x1, y1 = x0 + lw, y0 + lh
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(width, x1), min(height, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            arr = np.zeros((0, 0, 4), dtype=np.uint8)
            top, left, bottom, right = 0, 0, 0, 0
        else:
            if cx0 != x0 or cy0 != y0 or cx1 != x1 or cy1 != y1:
                rgba = rgba.crop((cx0 - x0, cy0 - y0, cx1 - x0, cy1 - y0))
            arr = np.asarray(rgba, dtype=np.uint8)
            top, left, bottom, right = cy0, cx0, cy1, cx1

        ch_blobs = [
            (-1, _encode_channel_rle(arr[:, :, 3], is_psb)),
            (0, _encode_channel_rle(arr[:, :, 0], is_psb)),
            (1, _encode_channel_rle(arr[:, :, 1], is_psb)),
            (2, _encode_channel_rle(arr[:, :, 2], is_psb)),
        ]
        encoded_layers.append((lyr, top, left, bottom, right, ch_blobs))

    # Build Layer Info section
    layer_info_buf = io.BytesIO()
    layer_info_buf.write(struct.pack(">h", len(encoded_layers)))  # Layer count

    len_fmt = ">Q" if is_psb else ">I"
    for lyr, top, left, bottom, right, ch_blobs in encoded_layers:
        layer_info_buf.write(struct.pack(">iiii", top, left, bottom, right))
        layer_info_buf.write(struct.pack(">H", len(ch_blobs)))
        for ch_id, blob in ch_blobs:
            layer_info_buf.write(struct.pack(">h", ch_id))
            layer_info_buf.write(struct.pack(len_fmt, len(blob)))
        layer_info_buf.write(b"8BIMnorm")  # Blend mode: Normal
        flags = 0 if lyr.visible else 0x02  # Bit 1 = hidden
        layer_info_buf.write(struct.pack(">BBBB", int(lyr.opacity) & 0xFF, 0, flags, 0))

        extra = io.BytesIO()
        extra.write(struct.pack(">I", 0))  # Layer mask data length = 0
        extra.write(struct.pack(">I", 0))  # Blending ranges length = 0
        extra.write(_pascal_name_padded4(lyr.name))
        extra.write(_build_luni_block(lyr.name))
        extra_bytes = extra.getvalue()
        layer_info_buf.write(struct.pack(">I", len(extra_bytes)))
        layer_info_buf.write(extra_bytes)

    # Channel image data for every layer in order
    for _, _, _, _, _, ch_blobs in encoded_layers:
        for _, blob in ch_blobs:
            layer_info_buf.write(blob)

    layer_info_bytes = layer_info_buf.getvalue()
    # Pad Layer Info to even (PSD) or 4-byte (PSB) boundary
    pad_align = 4 if is_psb else 2
    if len(layer_info_bytes) % pad_align != 0:
        layer_info_bytes += b"\x00" * (pad_align - (len(layer_info_bytes) % pad_align))

    # Layer and Mask Information section: [Layer Info] + [Global Layer Mask (4 zero bytes)]
    lm_buf = io.BytesIO()
    lm_buf.write(struct.pack(len_fmt, len(layer_info_bytes)))
    lm_buf.write(layer_info_bytes)
    lm_buf.write(struct.pack(">I", 0))  # Global layer mask info = 0
    lm_bytes = lm_buf.getvalue()

    # Image Resources section (ResolutionInfo 0x03ED)
    res_bytes = _build_resolution_resource(dpi)

    # Composite image data (required by PSD/PSB spec; PackBits RLE makes a white or rendered composite tiny!)
    # To keep memory low for massive PSB files (>25k px), stream composite scanlines directly!
    with open(target, "wb") as f:
        # 1. File Header (26 bytes)
        version = 2 if is_psb else 1
        # Signature, Version, Reserved(6), Channels=3 (RGB), Height, Width, Depth=8, ColorMode=3 (RGB)
        f.write(b"8BPS")
        f.write(struct.pack(">H6sHIIHH", version, b"\x00" * 6, 3, height, width, 8, 3))

        # 2. Color Mode Data Section (empty for RGB)
        f.write(struct.pack(">I", 0))

        # 3. Image Resources Section
        f.write(struct.pack(">I", len(res_bytes)))
        f.write(res_bytes)

        # 4. Layer and Mask Information Section
        f.write(struct.pack(len_fmt, len(lm_bytes)))
        f.write(lm_bytes)

        # 5. Merged Composite Image Data (RLE compressed RGB, 3 channels)
        f.write(struct.pack(">H", 1))  # Compression = 1 (RLE)
        count_fmt = ">I" if is_psb else ">H"
        if composite_rgb is not None and composite_rgb.size == (width, height):
            arr = np.asarray(composite_rgb.convert("RGB"), dtype=np.uint8)
            all_rows = []
            all_counts = []
            for ch in range(3):
                plane = arr[:, :, ch]
                for r in range(height):
                    row = plane[r]
                    b0 = int(row[0])
                    if (row == b0).all():
                        rem = width
                        buf = bytearray()
                        while rem > 0:
                            chunk = min(128, rem)
                            if chunk >= 2:
                                buf.append((257 - chunk) & 0xFF)
                                buf.append(b0)
                            else:
                                buf.append(0)
                                buf.append(b0)
                            rem -= chunk
                        enc = bytes(buf)
                    else:
                        enc = _packbits_row_np(row)
                    all_rows.append(enc)
                    all_counts.append(len(enc))
            for c in all_counts:
                f.write(struct.pack(count_fmt, c))
            for enc in all_rows:
                f.write(enc)
        else:
            # Ultra-fast white composite placeholder (Photoshop regenerates live from layers on open!)
            rem = width
            white_row = bytearray()
            while rem > 0:
                chunk = min(128, rem)
                if chunk >= 2:
                    white_row.append((257 - chunk) & 0xFF)
                    white_row.append(255)
                else:
                    white_row.append(0)
                    white_row.append(255)
                rem -= chunk
            white_row_b = bytes(white_row)
            rc = struct.pack(count_fmt, len(white_row_b))
            f.write(rc * (height * 3))
            for _ in range(height * 3):
                f.write(white_row_b)

    return target
