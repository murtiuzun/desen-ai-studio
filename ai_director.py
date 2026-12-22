# -*- coding: utf-8 -*-
"""
Desen AI Studio — Hybrid Turkish AI Design Director.
Interprets natural Turkish textile design prompts (e.g. "seçtiğim çiçeklerle bej-kırmızı ekoseli metraj desen yap",
"etek ucu kenar metraj", "tişört ön göğüs baskısı, yazı ortada") into a structured DesignPlan.
Tier 1: Optional Gemini API (if user enters key)
Tier 2: Optional Local Ollama (if running on localhost:11434)
Tier 3: Always-available Instant Offline Turkish Textile NLP Planner (rich desinatör rules + color harmony)
"""
from __future__ import annotations

import json
import re
import urllib.request
from typing import Dict, List, Optional, Tuple

TURKISH_COLORS: Dict[str, str] = {
    "beyaz": "#FAFAFA",
    "kırık beyaz": "#F6F3EC",
    "kirik beyaz": "#F6F3EC",
    "ekru": "#F2EDE0",
    "krem": "#F4ECDC",
    "bej": "#DFC9A6",
    "vizon": "#B7A696",
    "kum": "#D9C5A3",
    "siyah": "#141519",
    "antrasit": "#2B2E36",
    "füme": "#444852",
    "fume": "#444852",
    "gri": "#9AA0AA",
    "açık gri": "#D6D9DF",
    "lacivert": "#162447",
    "gece mavisi": "#101B38",
    "mavi": "#2A629A",
    "bebek mavisi": "#AED4EE",
    "bebe mavisi": "#AED4EE",
    "turkuaz": "#1E96A8",
    "petrol": "#174A5A",
    "kırmızı": "#B51E2B",
    "kirmizi": "#B51E2B",
    "bordo": "#5E1624",
    "vişne": "#7A1830",
    "pembe": "#E899B2",
    "pudra": "#F0D1DA",
    "fuşya": "#C7247A",
    "fusya": "#C7247A",
    "lila": "#C5B2DC",
    "mor": "#4B286D",
    "mürdüm": "#4E1E44",
    "yeşil": "#255941",
    "yesil": "#255941",
    "zümrüt": "#145A47",
    "zumrut": "#145A47",
    "haki": "#5E6340",
    "mint": "#B7E1D2",
    "su yeşili": "#B7E1D2",
    "sarı": "#E6B83A",
    "sari": "#E6B83A",
    "hardal": "#C79627",
    "altın": "#C8A24A",
    "altin": "#C8A24A",
    "turuncu": "#D96B27",
    "kiremit": "#B54A33",
    "kahverengi": "#4E3426",
    "kahve": "#5C3D2E",
    "taba": "#9E5A31",
    "camel": "#C19A6B",
}

PLAID_PRESETS: Dict[str, Dict] = {
    "burberry": {
        "base": "#D9C39E",
        "stripe_primary": "#1A1A1D",
        "stripe_secondary": "#FAFAFA",
        "accent": "#B51E2B",
        "style": "tartan",
    },
    "klasik_kirmizi": {
        "base": "#8F1822",
        "stripe_primary": "#162238",
        "stripe_secondary": "#1A4D36",
        "accent": "#E6C15A",
        "style": "tartan",
    },
    "lacivert_iskoç": {
        "base": "#182747",
        "stripe_primary": "#144A39",
        "stripe_secondary": "#0E1526",
        "accent": "#D4AE54",
        "style": "tartan",
    },
    "pastel_potikare": {
        "base": "#FAF7F2",
        "stripe_primary": "#E7B4C4",
        "stripe_secondary": "#D696AB",
        "accent": "#FFFFFF",
        "style": "gingham",
    },
    "siyah_beyaz": {
        "base": "#F5F5F5",
        "stripe_primary": "#1E2024",
        "stripe_secondary": "#5C6068",
        "accent": "#B51E2B",
        "style": "tartan",
    },
}


def _norm_tr(text: str) -> str:
    return (
        text.replace("İ", "i")
        .replace("I", "ı")
        .lower()
        .replace("\u0307", "")
        .replace("ğ", "g")
        .replace("ü", "u")
        .replace("ş", "s")
        .replace("ö", "o")
        .replace("ç", "c")
        .replace("ı", "i")
    )


def _extract_colors_from_prompt(prompt: str) -> List[str]:
    low = prompt.lower()
    found: List[Tuple[int, str]] = []
    # Match longest Turkish color names first
    for cname in sorted(TURKISH_COLORS.keys(), key=len, reverse=True):
        idx = low.find(cname)
        if idx != -1:
            hex_c = TURKISH_COLORS[cname]
            if hex_c not in [x[1] for x in found]:
                found.append((idx, hex_c))
    # Also match explicit #RRGGBB hex codes
    for m in re.finditer(r"#[0-9a-fA-F]{6}", prompt):
        found.append((m.start(), m.group(0).upper()))
    found.sort(key=lambda x: x[0])
    return [x[1] for x in found]


def _harmonize_bg_with_motifs(motifs: List[Dict]) -> Tuple[str, str, str]:
    """Pick a tasteful textile ground + accent palette harmonized with selected motifs."""
    colors = []
    for m in motifs:
        colors.extend(m.get("dominant_colors") or [])
    if not colors:
        return "#F6F3EC", "#1F2937", "#B51E2B"

    # Compute average brightness of motif pixels to pick contrasting clean ground
    lums = []
    for hx in colors[:6]:
        hx = hx.lstrip("#")
        if len(hx) == 6:
            r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
            lums.append(0.299 * r + 0.587 * g + 0.114 * b)
    avg_lum = sum(lums) / max(1, len(lums))
    accent = colors[0]
    secondary = colors[1] if len(colors) > 1 else "#1E293B"
    if avg_lum > 185:
        return "#18243E", "#0F172A", accent
    return "#F6F3EC", secondary, accent


def build_offline_plan(prompt: str, motifs: List[Dict], width_cm: float, height_cm: float) -> Dict:
    """Rich, zero-latency Turkish textile desinatör planner."""
    raw = (prompt or "").strip()
    n = _norm_tr(raw)
    found_colors = _extract_colors_from_prompt(raw)
    auto_bg, auto_sec, auto_acc = _harmonize_bg_with_motifs(motifs)

    # 1. Detect Layout Mode
    layout_mode = "seamless_half_drop"
    garment_hint = "metraj"
    if any(k in n for k in ("tisort", "t-shirt", "tshirt", "gogus", "sirt baski", "on baski", "tekli", "merkez", "metraji olmayan", "metrajsiz")):
        layout_mode = "placement_tshirt"
        garment_hint = "tişört baskısı"
    elif any(k in n for k in ("baklava zincir", "kafes zincir", "elmas zincir", "capraz kafes")):
        layout_mode = "chain_diamond"
        garment_hint = "baklava zincirleme metraj"
    elif any(k in n for k in ("dikey zincir", "yatay zincir", "sutun zincir")):
        layout_mode = "chain_stripe"
        garment_hint = "şerit zincirleme metraj"
    elif any(k in n for k in ("zincirleme", "zincir", "merdiven", "basamakli", "grek", "capraz dizi", "capraz sira")):
        layout_mode = "chain_diagonal"
        garment_hint = "çapraz zincirleme metraj"
    elif any(k in n for k in ("cift kenar", "iki kenar", "ust alt bordur")):
        layout_mode = "border_both"
        garment_hint = "çift kenar bordür metraj"
    elif any(k in n for k in ("kenar metraj", "kenar desen", "bordur", "etek ucu", "alttan yukari", "asagidan yukari", "etek kenar")):
        layout_mode = "border_bottom"
        garment_hint = "kenar bordürlü metraj"
    elif any(k in n for k in ("etek desen", "eteklik", "etek")):
        layout_mode = "border_bottom" if ("kenar" in n or "ucu" in n) else "seamless_half_drop"
        garment_hint = "etek deseni"
    elif any(k in n for k in ("sort desen", "paca", "sort")):
        layout_mode = "placement_shorts" if ("metraji olmayan" in n or "metrajsiz" in n or "paca" in n) else "seamless_toss"
        garment_hint = "şort deseni"
    elif any(k in n for k in ("duzenli", "simetrik", "sirali", "izgara", "grid")):
        layout_mode = "seamless_grid"
        garment_hint = "düzenli metraj"
    elif any(k in n for k in ("daginik", "serpme", "serpistir", "tropikal", "serbest")):
        layout_mode = "seamless_toss"
        garment_hint = "serpme metraj"
    elif any(k in n for k in ("yari damla", "half drop", "half-drop", "metraj", "repeat", "tekrarli", "kumas")):
        layout_mode = "seamless_half_drop"
        garment_hint = "yarım-damla metraj"

    # 2. Detect Background & Procedural Plaid / Ekose Style
    bg_style = "solid"
    bg_color = found_colors[0] if found_colors else auto_bg
    bg_color2 = found_colors[1] if len(found_colors) > 1 else auto_sec
    plaid_accent = found_colors[2] if len(found_colors) > 2 else auto_acc
    plaid_scale = 1.0
    weave_texture = True

    if any(k in n for k in ("seffaf", "transparan", "arkasi bos", "zeminsiz")):
        bg_style = "transparent"
        weave_texture = False
    elif any(k in n for k in ("capraz ekose", "verev ekose", "diagonal")):
        bg_style = "diagonal_plaid"
    elif any(k in n for k in ("potikare", "gingham", "kucuk kare")):
        bg_style = "gingham"
        if not found_colors:
            bg_color = "#FAF7F2"
            bg_color2 = auto_acc
    elif any(k in n for k in ("ekoseli", "ekose", "tartan", "burberry", "iskoc", "kareli")):
        bg_style = "tartan"
        if "burberry" in n:
            p = PLAID_PRESETS["burberry"]
            bg_color, bg_color2, plaid_accent = p["base"], p["stripe_primary"], p["accent"]
        elif not found_colors:
            # Default classic refined beige-navy-crimson textile tartan
            p = PLAID_PRESETS["burberry"]
            bg_color, bg_color2, plaid_accent = p["base"], p["stripe_primary"], p["accent"]
        else:
            bg_color = found_colors[0]
            bg_color2 = found_colors[1] if len(found_colors) > 1 else "#1A2233"
            plaid_accent = found_colors[2] if len(found_colors) > 2 else "#B51E2B"
    elif any(k in n for k in ("cizgili", "ince cizgi", "dikey cizgi", "yatay cizgi", "stripe")):
        bg_style = "stripes_h" if "yatay" in n else "stripes_v"
        if len(found_colors) < 2:
            bg_color2 = "#26334D" if bg_color.upper() in ("#FAFAFA", "#F6F3EC", "#F4ECDC") else "#F4ECDC"
    elif any(k in n for k in ("degrade", "gecisli", "ombre")):
        bg_style = "gradient"
        if len(found_colors) < 2:
            bg_color2 = "#DDE7F2" if bg_color.upper() in ("#FAFAFA", "#F6F3EC") else "#1B2845"

    if any(k in n for k in ("iri ekose", "buyuk ekose", "genis ekose")):
        plaid_scale = 1.45
    elif any(k in n for k in ("ince ekose", "kucuk ekose", "mini ekose", "sik ekose")):
        plaid_scale = 0.65

    # 3. Density, Scale, Rotation, Upscale rules
    density = "medium"
    if any(k in n for k in ("yogun", "sik", "dolu", "kalabalik", "bol")):
        density = "high"
    elif any(k in n for k in ("seyrek", "ferah", "minimal", "bosluklu", "sade", "az")):
        density = "low"

    motif_scale = 1.0
    if any(k in n for k in ("buyuk motif", "iri cicek", "iri", "buyuk", "dev")):
        motif_scale = 1.28
    elif any(k in n for k in ("kucuk", "mini", "ufak", "citir", "ince")):
        motif_scale = 0.72
    elif garment_hint == "şort deseni":
        motif_scale = 0.78

    rotation_mode = "natural"
    if any(k in n for k in ("tersli duzlu aynali", "aynali ters", "aynali")):
        rotation_mode = "two_way_mirror"
    elif any(k in n for k in ("tersli duzlu", "ters duz", "cift yon", "iki yon", "bas asagi", "180 derece")):
        rotation_mode = "two_way"
    elif any(k in n for k in ("4 yon", "dort yon", "90 derece")):
        rotation_mode = "four_way"
    elif any(k in n for k in ("sadece duz", "tek yon", "dik dursun", "duz dursun", "donmesin", "dik")):
        rotation_mode = "upright"
    elif any(k in n for k in ("360", "her yone", "tam don", "serbest yon", "dinamik", "hareketli", "acili")):
        rotation_mode = "full360"

    rot_label_map = {
        "natural": "Doğal Açı",
        "upright": "Tek Yön (Düz)",
        "two_way": "Tersli-Düzlü (0°/180°)",
        "two_way_mirror": "Tersli-Düzlü + Aynalı",
        "four_way": "4 Yönlü (0°/90°/180°/270°)",
        "full360": "Serbest 360°",
    }

    upscale_hint = None
    if any(k in n for k in ("buyutme", "orijinal boyutta", "asla buyutme")):
        upscale_hint = "no_enlarge"

    # Extract optional cm gap & motif size from Turkish prompt (e.g. "3 cm boşluk", "2.5 cm aralık", "motif 8 cm")
    gap_cm_hint: Optional[float] = None
    motif_cm_hint: Optional[float] = None
    m_gap = re.search(r"(\d+(?:[.,]\d+)?)\s*cm\s*(?:bosluk|aralik|mesafe|ara)", n)
    if not m_gap:
        m_gap = re.search(r"(?:bosluk|aralik|mesafe)\s*(\d+(?:[.,]\d+)?)\s*cm", n)
    if m_gap:
        gap_cm_hint = float(m_gap.group(1).replace(",", "."))

    m_size = re.search(r"(?:motif\w*|png\w*|cicek\w*|logo\w*|boyut\w*)\s*(\d+(?:[.,]\d+)?)\s*cm", n)
    if m_size:
        motif_cm_hint = float(m_size.group(1).replace(",", "."))

    # Human-readable Turkish summary for the UI badge
    bg_label_map = {
        "solid": "Düz Kumaş Zemin",
        "transparent": "Şeffaf Zemin",
        "tartan": "300 DPI Dokuma Ekose (Tartan)",
        "diagonal_plaid": "Çapraz (Verev) Ekose",
        "gingham": "Pötikare (Gingham)",
        "stripes_v": "Dikey İnce Çizgili",
        "stripes_h": "Yatay Çizgili",
        "gradient": "Yumuşak Degrade Zemin",
    }
    summary = (
        f"Plan: {garment_hint.title()} · {bg_label_map.get(bg_style, bg_style)} · "
        f"Yön: {rot_label_map.get(rotation_mode, rotation_mode)} · "
        f"{len(motifs)} seçili motif"
    )

    return {
        "source": "offline_turkish_director",
        "layout_mode": layout_mode,
        "garment_hint": garment_hint,
        "bg_style": bg_style,
        "bg_color": bg_color,
        "bg_color2": bg_color2,
        "plaid_accent": plaid_accent,
        "plaid_scale": plaid_scale,
        "weave_texture": weave_texture,
        "density": density,
        "motif_scale": motif_scale,
        "rotation_mode": rotation_mode,
        "upscale_hint": upscale_hint,
        "gap_cm_hint": gap_cm_hint,
        "motif_cm_hint": motif_cm_hint,
        "summary": summary,
    }


def _try_gemini_plan(prompt: str, motifs: List[Dict], base_plan: Dict, api_key: str) -> Optional[Dict]:
    if not api_key or len(api_key.strip()) < 15:
        return None
    motif_desc = [
        {"name": m["name"], "role": m["role"], "colors": m.get("dominant_colors", [])[:2], "px": f"{m['width']}x{m['height']}"}
        for m in motifs[:15]
    ]
    sys_inst = (
        "Sen profesyonel bir Türk tekstil desinatörüsün. Kullanıcının Türkçe desen komutunu ve seçili PNG/SVG motiflerini analiz et "
        "ve SADECE geçerli bir JSON objesi döndür. Geçerli alanlar:\n"
        "- layout_mode: 'seamless_half_drop' | 'seamless_grid' | 'seamless_toss' | 'chain_diagonal' | 'chain_diamond' | 'chain_stripe' | 'border_bottom' | 'border_both' | 'placement_tshirt' | 'placement_shorts'\n"
        "- bg_style: 'solid' | 'transparent' | 'tartan' | 'diagonal_plaid' | 'gingham' | 'stripes_v' | 'stripes_h' | 'gradient'\n"
        "- bg_color, bg_color2, plaid_accent: '#RRGGBB'\n"
        "- plaid_scale: 0.6..1.6\n"
        "- density: 'low' | 'medium' | 'high'\n"
        "- motif_scale: 0.65..1.45\n"
        "- rotation_mode: 'upright' | 'natural' | 'full360'\n"
        "- summary: Kısa Türkçe tasarım özeti (1 cümle)\n"
        "JSON dışında hiçbir açıklama yazma."
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": f"{sys_inst}\n\nKullanıcı Komutu: {prompt}\nSeçili Motifler: {json.dumps(motif_desc, ensure_ascii=False)}"
                    }
                ]
            }
        ],
        "generationConfig": {"temperature": 0.25, "responseMimeType": "application/json"},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key.strip()}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        txt = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            merged = dict(base_plan)
            for k in (
                "layout_mode", "bg_style", "bg_color", "bg_color2", "plaid_accent",
                "plaid_scale", "density", "motif_scale", "rotation_mode", "summary"
            ):
                if k in parsed and parsed[k] is not None:
                    merged[k] = parsed[k]
            merged["source"] = "gemini_ai_director"
            return merged
    except Exception:
        return None
    return None


def _try_ollama_plan(prompt: str, motifs: List[Dict], base_plan: Dict) -> Optional[Dict]:
    """Use local Ollama if server is already running (non-blocking 6s timeout)."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1.2) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name") for m in tags.get("models", []) if m.get("name")]
        if not models:
            return None
        chosen = models[0]
        body = {
            "model": chosen,
            "stream": False,
            "format": "json",
            "prompt": (
                "Türkçe tekstil desen komutunu JSON'a çevir. Sadece JSON dön: "
                "{layout_mode, bg_style, bg_color, bg_color2, plaid_accent, density, motif_scale, rotation_mode, summary}.\n"
                f"Komut: {prompt}\nVarsayılan: {json.dumps(base_plan, ensure_ascii=False)}"
            ),
        }
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        parsed = json.loads(out.get("response", "{}"))
        if isinstance(parsed, dict) and parsed.get("layout_mode"):
            merged = dict(base_plan)
            for k in ("layout_mode", "bg_style", "bg_color", "bg_color2", "plaid_accent", "density", "motif_scale", "rotation_mode", "summary"):
                if k in parsed and parsed[k]:
                    merged[k] = parsed[k]
            merged["source"] = f"ollama ({chosen})"
            return merged
    except Exception:
        return None
    return None


def create_design_plan(
    prompt: str,
    motifs: List[Dict],
    width_cm: float,
    height_cm: float,
    gemini_api_key: str = "",
    use_ollama: bool = True,
) -> Dict:
    base = build_offline_plan(prompt, motifs, width_cm, height_cm)
    if gemini_api_key and prompt.strip():
        gem = _try_gemini_plan(prompt, motifs, base, gemini_api_key)
        if gem:
            return gem
    if use_ollama and prompt.strip():
        oll = _try_ollama_plan(prompt, motifs, base)
        if oll:
            return oll
    return base
