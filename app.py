# -*- coding: utf-8 -*-
"""
Desen AI Studio v1.0 — Yapay Zekâ Destekli Kayıpsız Tekstil Desen Stüdyosu
© 2026 MurtiUzun (MURTİ UZUN). Tüm Hakları Saklıdır.
"""
from __future__ import annotations

import base64
import ctypes
import json
import os
import random
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Dict, List, Optional

import webview

from ai_director import create_design_plan
from pattern_engine import (
    export_full_resolution,
    generate_placements,
    render_preview,
)
from pro_tools import COLORWAY_PRESETS
from upscale_engine import _remove_border_solid_bg, analyze_motif_image, trim_transparent_bbox

APP_TITLE = "Desen AI Studio v2.0 PRO — Yapay Zekâ Destekli Kayıpsız Tekstil Desen Stüdyosu"
APP_DIR = Path(__file__).resolve().parent
UI_PATH = APP_DIR / "ui" / "index.html"
ASSETS_DIR = APP_DIR / "assets"
LOGO_PNG = ASSETS_DIR / "app_logo.png"
ICON_ICO = ASSETS_DIR / "app_icon.ico"
CONFIG_PATH = APP_DIR / "settings.json"
DEFAULT_OUT_DIR = APP_DIR / "cikti"

SUPPORTED_EXTS = {".png", ".svg", ".webp", ".jpg", ".jpeg", ".tif", ".tiff"}

_WIN: Dict[str, Optional[webview.Window]] = {"win": None}

DEFAULT_SETTINGS = {
    "output_dir": str(DEFAULT_OUT_DIR),
    "width_cm": 50.0,
    "height_cm": 50.0,
    "dpi": 300,
    "gap_cm": 1.5,
    "global_motif_cm": 0.0,
    "upscale_mode": "auto",  # "auto" | "no_enlarge"
    "orientation_mode": "auto",  # "auto" | "two_way" | "two_way_mirror" | "four_way" | "full360" | "upright"
    "theme": "dark",
    "gemini_api_key": "",
    "use_ollama": True,
}


def _load_settings() -> Dict:
    data = dict(DEFAULT_SETTINGS)
    if CONFIG_PATH.is_file():
        try:
            saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                data.update(saved)
        except Exception:
            pass
    return data


def _save_settings(data: Dict) -> None:
    try:
        CONFIG_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def _logo_data_url() -> str:
    if LOGO_PNG.is_file():
        try:
            return "data:image/png;base64," + base64.b64encode(LOGO_PNG.read_bytes()).decode("ascii")
        except Exception:
            pass
    return ""


def _windows_prefers_dark() -> bool:
    try:
        import winreg
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
        ) as k:
            val, _ = winreg.QueryValueEx(k, "AppsUseLightTheme")
            return int(val) == 0
    except Exception:
        return True


def _apply_win32_titlebar(title: str, theme_mode: str = "dark") -> None:
    if sys.platform != "win32":
        return
    try:
        hwnd = ctypes.windll.user32.FindWindowW(None, title)
        if not hwnd:
            return
        is_dark = _windows_prefers_dark() if theme_mode == "system" else (theme_mode != "light")
        val = ctypes.c_int(1 if is_dark else 0)
        for attr in (20, 19):
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(val), ctypes.sizeof(val))
    except Exception:
        pass


def _find_photoshop_exe() -> Optional[Path]:
    for root in (Path(r"C:\Program Files\Adobe"), Path(r"D:\Program Files\Adobe")):
        if root.is_dir():
            found = sorted(root.glob("Adobe Photoshop*/Photoshop.exe"), reverse=True)
            if found:
                return found[0]
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\Photoshop.exe") as k:
            val, _ = winreg.QueryValueEx(k, "")
            if val and Path(val).is_file():
                return Path(val)
    except Exception:
        pass
    return None


class DesenStudioBridge:
    """All internal fields strictly start with `_` so pywebview never serializes them."""

    def __init__(self) -> None:
        self._settings: Dict = _load_settings()
        self._motifs: Dict[str, Dict] = {}  # id -> motif metadata
        self._motif_order: List[str] = []
        self._current_plan: Optional[Dict] = None
        self._current_placements: List[Dict] = []
        self._last_prompt: str = ""
        self._last_seed: int = 1001
        self._last_export_path: str = ""
        self._busy: bool = False

    def _emit_js(self, fn_name: str, payload: Dict) -> None:
        win = _WIN.get("win")
        if not win:
            return
        try:
            js = f"window.{fn_name} && window.{fn_name}({json.dumps(payload, ensure_ascii=False)});"
            win.evaluate_js(js)
        except Exception:
            pass

    def _emit_status(self, message: str, busy: Optional[bool] = None) -> None:
        payload = {"message": message}
        if busy is not None:
            payload["busy"] = busy
        self._emit_js("onStudioStatus", payload)

    def get_init_state(self) -> Dict:
        return {
            "app_name": "Desen AI Studio",
            "version": "2.0.0",
            "settings": dict(self._settings),
            "logo_url": _logo_data_url(),
            "has_photoshop": _find_photoshop_exe() is not None,
            "colorways": COLORWAY_PRESETS,
            "motifs": [self._motifs[mid] for mid in self._motif_order if mid in self._motifs],
        }

    def save_settings(self, new_settings: Dict) -> Dict:
        if isinstance(new_settings, dict):
            self._settings.update(new_settings)
            _save_settings(self._settings)
            if "theme" in new_settings:
                threading.Thread(
                    target=_apply_win32_titlebar,
                    args=(APP_TITLE, str(new_settings["theme"])),
                    daemon=True,
                ).start()
        return {"ok": True, "settings": dict(self._settings)}

    def set_theme(self, mode: str) -> Dict:
        self._settings["theme"] = mode
        _save_settings(self._settings)
        threading.Thread(target=_apply_win32_titlebar, args=(APP_TITLE, mode), daemon=True).start()
        return {"ok": True, "theme": mode}

    def pick_output_dir(self) -> Dict:
        win = _WIN.get("win")
        if not win:
            return {"ok": False}
        res = win.create_file_dialog(webview.FileDialog.FOLDER)
        if not res:
            return {"ok": False, "cancelled": True}
        chosen = res[0] if isinstance(res, (list, tuple)) else str(res)
        self._settings["output_dir"] = str(chosen)
        _save_settings(self._settings)
        return {"ok": True, "output_dir": str(chosen)}

    def open_output_dir(self) -> Dict:
        target = Path(self._settings.get("output_dir") or DEFAULT_OUT_DIR)
        target.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(target))
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def open_in_photoshop(self, file_path: str = "") -> Dict:
        target = Path(file_path or self._last_export_path)
        if not target.is_file():
            return {"ok": False, "error": "Önce bir PSD dosyası dışa aktarın."}
        try:
            ps = _find_photoshop_exe()
            if ps:
                subprocess.Popen([str(ps), str(target)])
            else:
                os.startfile(str(target))
            return {"ok": True, "path": str(target)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    # --- MOTIF POOL ---
    def _ingest_paths(self, paths: List[Path]) -> Dict:
        added: List[Dict] = []
        errors: List[str] = []
        valid_files: List[Path] = []
        for p in paths:
            if p.is_dir():
                for child in sorted(p.iterdir()):
                    if child.is_file() and child.suffix.lower() in SUPPORTED_EXTS:
                        valid_files.append(child)
            elif p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
                valid_files.append(p)

        for f in valid_files:
            try:
                info = analyze_motif_image(f)
                mid = info["id"]
                if mid not in self._motifs:
                    self._motif_order.append(mid)
                self._motifs[mid] = info
                added.append(info)
            except Exception as exc:
                errors.append(f"{f.name}: {exc}")

        all_list = [self._motifs[mid] for mid in self._motif_order if mid in self._motifs]
        return {"ok": True, "added": len(added), "motifs": all_list, "errors": errors[:5]}

    def pick_motif_files(self) -> Dict:
        win = _WIN.get("win")
        if not win:
            return {"ok": False}
        res = win.create_file_dialog(
            webview.FileDialog.OPEN,
            allow_multiple=True,
            file_types=(
                "Görsel Motifler (*.png;*.svg;*.webp;*.jpg;*.jpeg;*.tif;*.tiff)",
                "Tüm Dosyalar (*.*)",
            ),
        )
        if not res:
            return {"ok": False, "cancelled": True}
        paths = [Path(p) for p in (res if isinstance(res, (list, tuple)) else [res])]
        return self._ingest_paths(paths)

    def pick_motif_folder(self) -> Dict:
        win = _WIN.get("win")
        if not win:
            return {"ok": False}
        res = win.create_file_dialog(webview.FileDialog.FOLDER)
        if not res:
            return {"ok": False, "cancelled": True}
        chosen = Path(res[0] if isinstance(res, (list, tuple)) else str(res))
        return self._ingest_paths([chosen])

    def add_motif_paths(self, path_list: List[str]) -> Dict:
        return self._ingest_paths([Path(p) for p in (path_list or [])])

    def toggle_motif_role(self, motif_id: str) -> Dict:
        m = self._motifs.get(motif_id)
        if not m:
            return {"ok": False}
        order = ("graphic", "chain", "text")
        cur = m.get("role", "graphic")
        m["role"] = order[(order.index(cur) + 1) % len(order)] if cur in order else "chain"
        return {"ok": True, "motif": m}

    def set_motif_size_cm(self, motif_id: str, target_cm: float) -> Dict:
        m = self._motifs.get(motif_id)
        if not m:
            return {"ok": False}
        val = max(0.0, min(200.0, float(target_cm or 0.0)))
        m["target_cm"] = round(val, 2)
        return {"ok": True, "motif": m}

    def remove_motif_bg(self, motif_id: str) -> Dict:
        """1-Click clean white/solid background remover for opaque downloaded PNG/JPG motifs."""
        m = self._motifs.get(motif_id)
        if not m or m.get("is_svg"):
            return {"ok": False, "error": "Bu görsel zaten vektör veya bulunamadı."}
        try:
            from PIL import Image
            src = Path(m["path"])
            im = Image.open(src).convert("RGBA")
            cleaned = trim_transparent_bbox(_remove_border_solid_bg(im, tol=28), pad=2)
            clean_dir = APP_DIR / "models" / "_clean_bg"
            clean_dir.mkdir(parents=True, exist_ok=True)
            out_p = clean_dir / f"{src.stem}_{motif_id}_seffaf.png"
            cleaned.save(out_p, format="PNG")
            new_info = analyze_motif_image(out_p)
            # Keep same ID, stem, role, target_cm so selections & placements stay seamless!
            new_info["id"] = motif_id
            new_info["stem"] = m["stem"]
            new_info["name"] = m["name"]
            new_info["role"] = m.get("role", new_info["role"])
            new_info["target_cm"] = m.get("target_cm", 0)
            self._motifs[motif_id] = new_info
            for p in self._current_placements:
                if p.get("motif_id") == motif_id:
                    p["path"] = str(out_p)
            return {"ok": True, "motif": new_info}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def apply_colorway(self, payload: Dict) -> Dict:
        """Apply a shade-preserving LAB colorway preset or custom ground/motif tint live."""
        if not self._current_plan:
            return {"ok": False, "error": "Önce bir desen üretin."}
        if "bg_color" in payload and payload["bg_color"] is not None:
            self._current_plan["bg_color"] = payload["bg_color"]
            if self._current_plan.get("bg_style") == "transparent":
                self._current_plan["bg_style"] = "solid"
        if "bg_color2" in payload and payload["bg_color2"] is not None:
            self._current_plan["bg_color2"] = payload["bg_color2"]
        if "plaid_accent" in payload and payload["plaid_accent"] is not None:
            self._current_plan["plaid_accent"] = payload["plaid_accent"]
        if "motif_tint" in payload:
            self._current_plan["motif_tint"] = payload["motif_tint"] or None
        width_cm = max(5.0, min(500.0, float(payload.get("width_cm") or self._settings.get("width_cm", 50.0))))
        height_cm = max(5.0, min(500.0, float(payload.get("height_cm") or self._settings.get("height_cm", 50.0))))
        view_mode = str(payload.get("view_mode") or "1x1")
        prev = render_preview(self._current_plan, self._current_placements, width_cm, height_cm, preview_max_px=920, view_mode=view_mode)
        return {"ok": True, "plan": self._current_plan, "placements": self._current_placements, **prev}

    def remove_motif(self, motif_id: str) -> Dict:
        self._motifs.pop(motif_id, None)
        self._motif_order = [x for x in self._motif_order if x != motif_id]
        return {"ok": True, "motifs": [self._motifs[mid] for mid in self._motif_order if mid in self._motifs]}

    def clear_motifs(self) -> Dict:
        self._motifs.clear()
        self._motif_order.clear()
        self._current_placements = []
        return {"ok": True, "motifs": []}

    # --- PATTERN GENERATION & INTERACTIVE PREVIEW ---
    def generate_pattern(self, payload: Dict) -> Dict:
        selected_ids = payload.get("selected_ids") or []
        prompt = str(payload.get("prompt") or "").strip()
        width_cm = max(5.0, min(500.0, float(payload.get("width_cm") or self._settings.get("width_cm", 50.0))))
        height_cm = max(5.0, min(500.0, float(payload.get("height_cm") or self._settings.get("height_cm", 50.0))))
        dpi = max(72, min(1200, int(payload.get("dpi") or self._settings.get("dpi", 300))))
        gap_cm = max(0.0, min(100.0, float(payload.get("gap_cm") if payload.get("gap_cm") is not None else self._settings.get("gap_cm", 1.5))))
        global_motif_cm = max(0.0, min(200.0, float(payload.get("global_motif_cm") if payload.get("global_motif_cm") is not None else self._settings.get("global_motif_cm", 0.0))))
        upscale_mode = str(payload.get("upscale_mode") or self._settings.get("upscale_mode", "auto"))
        orientation_mode = str(payload.get("orientation_mode") or self._settings.get("orientation_mode", "auto"))
        tile_2x2 = bool(payload.get("tile_2x2", False))
        new_seed = bool(payload.get("new_seed", False))

        # Apply any per-motif cm overrides sent from UI cards
        motif_sizes = payload.get("motif_sizes_cm") or {}
        if isinstance(motif_sizes, dict):
            for mid, val in motif_sizes.items():
                if mid in self._motifs:
                    self._motifs[mid]["target_cm"] = max(0.0, min(200.0, float(val or 0.0)))

        selected_motifs = [self._motifs[mid] for mid in selected_ids if mid in self._motifs]
        if not selected_motifs:
            return {"ok": False, "error": "Lütfen sol havuzdan en az 1 PNG veya SVG motif seçin."}

        # Persist user size/DPI preferences
        self._settings["width_cm"] = width_cm
        self._settings["height_cm"] = height_cm
        self._settings["dpi"] = dpi
        self._settings["gap_cm"] = gap_cm
        self._settings["global_motif_cm"] = global_motif_cm
        self._settings["upscale_mode"] = upscale_mode
        self._settings["orientation_mode"] = orientation_mode
        _save_settings(self._settings)

        seed = random.randint(1000, 999999) if (new_seed or not self._current_placements or prompt != self._last_prompt) else self._last_seed
        self._last_seed = seed
        self._last_prompt = prompt

        plan = create_design_plan(
            prompt=prompt,
            motifs=selected_motifs,
            width_cm=width_cm,
            height_cm=height_cm,
            gemini_api_key=str(self._settings.get("gemini_api_key", "")),
            use_ollama=bool(self._settings.get("use_ollama", True)),
        )
        # Prompt hints apply when user hasn't locked explicit values
        eff_gap_cm = float(plan["gap_cm_hint"]) if (plan.get("gap_cm_hint") is not None and payload.get("gap_cm_user") is not True) else gap_cm
        eff_global_cm = float(plan["motif_cm_hint"]) if (plan.get("motif_cm_hint") is not None and global_motif_cm <= 0) else global_motif_cm

        if orientation_mode != "auto":
            plan["rotation_mode"] = orientation_mode
            rot_labels = {
                "upright": "Tek Yön (Düz)",
                "two_way": "Tersli-Düzlü (0°/180°)",
                "two_way_mirror": "Tersli-Düzlü + Aynalı",
                "four_way": "4 Yönlü (0°/90°/180°/270°)",
                "full360": "Serbest 360°",
            }
            if "Yön:" in plan.get("summary", ""):
                parts = plan["summary"].split("·")
                plan["summary"] = "·".join(
                    f" Yön: {rot_labels.get(orientation_mode, orientation_mode)} " if "Yön:" in pt else pt
                    for pt in parts
                )

        placements = generate_placements(
            motifs=selected_motifs,
            plan=plan,
            width_cm=width_cm,
            height_cm=height_cm,
            dpi=dpi,
            seed=seed,
            upscale_mode=upscale_mode,
            gap_cm=eff_gap_cm,
            global_motif_cm=eff_global_cm,
            no_overlap=True,
        )
        plan["summary"] = f"{plan.get('summary', '')} · Boşluk ≥ {eff_gap_cm:.1f} cm (Çakışmasız)"
        self._current_plan = plan
        self._current_placements = placements

        prev = render_preview(
            plan, placements, width_cm, height_cm, preview_max_px=920,
            tile_2x2=tile_2x2, view_mode=str(payload.get("view_mode") or ("2x2" if tile_2x2 else "1x1")),
        )
        return {
            "ok": True,
            "plan": plan,
            "placements": placements,
            "seed": seed,
            "canvas_px": [int(round((width_cm / 2.54) * dpi)), int(round((height_cm / 2.54) * dpi))],
            **prev,
        }

    def update_preview(self, payload: Dict) -> Dict:
        if not self._current_plan:
            return {"ok": False, "error": "Önce bir desen üretin."}
        if "placements" in payload and isinstance(payload["placements"], list):
            self._current_placements = payload["placements"]
        if "plan_override" in payload and isinstance(payload["plan_override"], dict):
            self._current_plan.update(payload["plan_override"])
        width_cm = max(5.0, min(500.0, float(payload.get("width_cm") or self._settings.get("width_cm", 50.0))))
        height_cm = max(5.0, min(500.0, float(payload.get("height_cm") or self._settings.get("height_cm", 50.0))))
        view_mode = str(payload.get("view_mode") or ("2x2" if payload.get("tile_2x2") else "1x1"))
        prev = render_preview(self._current_plan, self._current_placements, width_cm, height_cm, preview_max_px=920, view_mode=view_mode)
        return {
            "ok": True,
            "plan": self._current_plan,
            "placements": self._current_placements,
            **prev,
        }

    # --- EXPORT (PSD / PNG / TIF / JPG + 1-CLICK OPEN IN PHOTOSHOP) ---
    def export_design(self, payload: Dict) -> Dict:
        if self._busy:
            return {"ok": False, "error": "Dışa aktarım zaten devam ediyor..."}
        if not self._current_plan or not self._current_placements:
            return {"ok": False, "error": "Dışa aktarılacak aktif desen yok. Önce Desen Üret'e basın."}

        fmt = str(payload.get("format") or "psd").lower()
        open_ps = bool(payload.get("open_photoshop", False))
        sep_colors = max(2, min(12, int(payload.get("sep_colors") or 6)))
        width_cm = max(5.0, min(500.0, float(payload.get("width_cm") or self._settings.get("width_cm", 50.0))))
        height_cm = max(5.0, min(500.0, float(payload.get("height_cm") or self._settings.get("height_cm", 50.0))))
        dpi = max(72, min(1200, int(payload.get("dpi") or self._settings.get("dpi", 300))))
        upscale_mode = str(payload.get("upscale_mode") or self._settings.get("upscale_mode", "auto"))
        if self._current_plan.get("upscale_hint") == "no_enlarge":
            upscale_mode = "no_enlarge"

        out_dir = Path(self._settings.get("output_dir") or DEFAULT_OUT_DIR)
        ts = time.strftime("%Y%m%d_%H%M%S")
        garment = self._current_plan.get("garment_hint", "desen").replace(" ", "_")
        base_name = f"DesenAI_{garment}_{ts}"

        self._busy = True

        def _worker():
            try:
                res = export_full_resolution(
                    plan=self._current_plan,
                    placements=self._current_placements,
                    width_cm=width_cm,
                    height_cm=height_cm,
                    dpi=dpi,
                    out_dir=out_dir,
                    base_name=base_name,
                    fmt=fmt,
                    upscale_mode=upscale_mode,
                    sep_colors=sep_colors,
                    progress_cb=lambda msg: self._emit_status(msg, busy=True),
                )
                self._last_export_path = res["path"]
                if open_ps and fmt in ("psd", "colorsep_psd"):
                    self._emit_status("Adobe Photoshop'ta açılıyor...", busy=True)
                    self.open_in_photoshop(res["path"])
                self._emit_js("onExportComplete", res)
            except Exception as exc:
                self._emit_js("onExportComplete", {"ok": False, "error": str(exc)})
            finally:
                self._busy = False
                self._emit_status("Hazır.", busy=False)

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "started": True}

    def open_external_url(self, url: str) -> Dict:
        try:
            webbrowser.open(url)
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}


def main() -> None:
    DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    bridge = DesenStudioBridge()
    win = webview.create_window(
        APP_TITLE,
        url=UI_PATH.as_uri(),
        js_api=bridge,
        width=1360,
        height=860,
        min_size=(1020, 660),
        resizable=True,
        background_color="#0e1117",
    )
    _WIN["win"] = win

    def _on_loaded():
        time.sleep(0.15)
        _apply_win32_titlebar(APP_TITLE, str(bridge._settings.get("theme", "dark")))

    win.events.loaded += _on_loaded
    webview.start(gui="edgechromium", icon=str(ICON_ICO) if ICON_ICO.is_file() else None)


if __name__ == "__main__":
    main()
