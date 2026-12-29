"""Shared frontend rendering, assets, and browser integration."""

import base64
from functools import lru_cache
from html import escape
import json
import os
from pathlib import Path

import streamlit as st
from streamlit import file_util
import streamlit.components.v1 as components

from src.core.issue_logging import get_issue_logger
from src.core.settings import get_api_url
from src.frontend.components.bridge import build_bridge_js

API_URL = get_api_url()
FRONTEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
issue_logger = get_issue_logger()


@st.cache_resource
def request_store():
    return {}


def is_asgi_boot() -> bool:
    """Return True when served through the Starlette ASGI boot wrapper."""
    return os.environ.get("BAVATINI_ASGI_BOOT") == "1"


@lru_cache(maxsize=32)
def _read_png_data_uri_raw(path: str, mtime_ns: int) -> str:
    del mtime_ns
    image = Path(path).read_bytes()
    return f"data:image/png;base64,{base64.b64encode(image).decode('ascii')}"


@st.cache_data
def _load_png_data_uri_cached(path: str, mtime_ns: int) -> str:
    return _read_png_data_uri_raw(path, mtime_ns)


def load_png_data_uri(path: str) -> str:
    file_path = Path(path)
    return _read_png_data_uri_raw(str(file_path), file_path.stat().st_mtime_ns)


@st.cache_data
def _load_suggestions_cached(path: str, mtime_ns: int):
    del mtime_ns
    suggestions = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(suggestions, list) or not all(
        isinstance(item, dict)
        and all(
            isinstance(item.get(key), str) and item[key]
            for key in ("label", "question", "category")
        )
        for item in suggestions
    ):
        raise ValueError(
            "Suggestion data must contain label, question, and category strings"
        )
    return suggestions


def load_suggestions(path: str):
    file_path = Path(path)
    return _load_suggestions_cached(str(file_path), file_path.stat().st_mtime_ns)


def show_api_error(response, fallback: str) -> None:
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    st.error(detail or fallback)


def _initial_theme() -> str:
    """Return the persisted theme from the request cookie, defaulting to light."""
    try:
        return (
            "dark"
            if st.context.cookies.get("bavatini-theme") == "dark"
            else "light"
        )
    except Exception:
        return "light"


def _initial_sidebar_state() -> str:
    """Default to a collapsed sidebar on mobile user agents."""
    try:
        user_agent = (st.context.headers.get("user-agent") or "").lower()
        if any(
            token in user_agent
            for token in ("mobile", "android", "iphone", "ipad", "ipod")
        ):
            return "collapsed"
    except Exception:
        pass
    return "expanded"


@lru_cache(maxsize=4)
def _build_splash_scene_data_uri(dark: bool) -> str:
    """Build a theme-aware SVG workspace scene with animated circuit line colors."""
    card_bg = "#211A2E" if dark else "#FFFFFF"
    card_border = "#3A304A" if dark else "#E2DDF0"
    muted_fill = "#312542" if dark else "#EDE7FF"
    track_fill = "#2B2043" if dark else "#F4F2F8"
    trace = "#4D3C68" if dark else "#D6CEE8"
    purple = "#C084FC" if dark else "#8B5CF6"
    violet = "#A855F7" if dark else "#7C3AED"
    blue = "#60A5FA" if dark else "#3B82F6"
    cyan = "#22D3EE" if dark else "#06B6D4"
    sky = "#67E8F9" if dark else "#38BDF8"
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 520" fill="none">
  <defs>
    <linearGradient id="accentBar" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="{violet}"/>
      <stop offset="50%" stop-color="{blue}"/>
      <stop offset="100%" stop-color="{cyan}"/>
    </linearGradient>
    <linearGradient id="circuitFlow" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="{purple}">
        <animate attributeName="stop-color" values="{purple};{blue};{cyan};{purple}" dur="2s" repeatCount="indefinite"/>
      </stop>
      <stop offset="50%" stop-color="{cyan}">
        <animate attributeName="stop-color" values="{cyan};{purple};{blue};{cyan}" dur="2s" repeatCount="indefinite"/>
      </stop>
      <stop offset="100%" stop-color="{sky}">
        <animate attributeName="stop-color" values="{sky};{violet};{cyan};{sky}" dur="2s" repeatCount="indefinite"/>
      </stop>
    </linearGradient>
    <linearGradient id="chartArea" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{cyan}" stop-opacity="0.28"/>
      <stop offset="100%" stop-color="{cyan}" stop-opacity="0.02"/>
    </linearGradient>
    <filter id="cardShadow" x="-10%" y="-10%" width="120%" height="125%">
      <feDropShadow dx="0" dy="10" stdDeviation="12" flood-color="#1A083B" flood-opacity="{0.38 if dark else 0.09}"/>
    </filter>
  </defs>

  <!-- Base PCB-style 45-deg stepped circuit traces -->
  <g stroke="{trace}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">
    <path d="M332 132 V92 L316 76 V42"/>
    <path d="M346 132 V68 L334 56 V26"/>
    <path d="M374 132 V68 L386 56 V26"/>
    <path d="M388 132 V92 L404 76 V42"/>
    <path d="M318 132 V104 L298 84 V62"/>
    <path d="M402 132 V104 L422 84 V62"/>

    <path d="M332 388 V428 L316 444 V478"/>
    <path d="M346 388 V452 L334 464 V494"/>
    <path d="M374 388 V452 L386 464 V494"/>
    <path d="M388 388 V428 L404 444 V478"/>
    <path d="M318 388 V416 L298 436 V458"/>
    <path d="M402 388 V416 L422 436 V458"/>

    <path d="M210 218 H152 L126 192 H52"/>
    <path d="M210 234 H136 L112 210 H34"/>
    <path d="M210 252 H116 L96 272 H24"/>
    <path d="M210 272 H132 L104 300 H42"/>
    <path d="M210 290 H148 L120 318 H68"/>
    <path d="M210 306 H166 L142 330 H86"/>

    <path d="M510 218 H568 L594 192 H668"/>
    <path d="M510 234 H584 L608 210 H686"/>
    <path d="M510 252 H604 L624 272 H696"/>
    <path d="M510 272 H588 L616 300 H678"/>
    <path d="M510 290 H572 L600 318 H652"/>
    <path d="M510 306 H554 L578 330 H634"/>
  </g>

  <!-- Animated circuit line color & flowing energy pulses -->
  <g stroke="url(#circuitFlow)" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="28 16">
    <animate attributeName="stroke-dashoffset" values="46;0" dur="1.2s" repeatCount="indefinite"/>
    <path d="M360 132 V24"/>
    <path d="M360 388 V496"/>
    <path d="M210 243 H126 L102 219 H72"/>
    <path d="M210 281 H140 L114 307 H84"/>
    <path d="M510 243 H594 L618 219 H648"/>
    <path d="M510 281 H580 L606 307 H636"/>
    <path d="M374 132 V68 L386 56 V26"/>
    <path d="M374 388 V452 L386 464 V494"/>
    <path d="M346 132 V68 L334 56 V26"/>
    <path d="M346 388 V452 L334 464 V494"/>
    <path d="M210 234 H136 L112 210 H34"/>
    <path d="M510 234 H584 L608 210 H686"/>
  </g>

  <!-- Terminal nodes -->
  <circle cx="360" cy="24" r="4.2" fill="{purple}">
    <animate attributeName="fill" values="{purple};{cyan};{purple}" dur="2.2s" repeatCount="indefinite"/>
    <animate attributeName="r" values="3.8;5.2;3.8" dur="1.6s" repeatCount="indefinite"/>
  </circle>
  <circle cx="334" cy="26" r="3" fill="{trace}"/>
  <circle cx="386" cy="26" r="3.2" fill="{cyan}">
    <animate attributeName="fill" values="{cyan};{purple};{cyan}" dur="2.2s" repeatCount="indefinite"/>
  </circle>
  <circle cx="316" cy="42" r="2.8" fill="{trace}"/>
  <circle cx="404" cy="42" r="2.8" fill="{trace}"/>

  <circle cx="360" cy="496" r="4.2" fill="{purple}">
    <animate attributeName="fill" values="{purple};{cyan};{purple}" dur="2.2s" repeatCount="indefinite"/>
    <animate attributeName="r" values="3.8;5.2;3.8" dur="1.6s" repeatCount="indefinite"/>
  </circle>
  <circle cx="334" cy="494" r="3" fill="{trace}"/>
  <circle cx="386" cy="494" r="3.2" fill="{cyan}">
    <animate attributeName="fill" values="{cyan};{purple};{cyan}" dur="2.2s" repeatCount="indefinite"/>
  </circle>
  <circle cx="316" cy="478" r="2.8" fill="{trace}"/>
  <circle cx="404" cy="478" r="2.8" fill="{trace}"/>

  <circle cx="52" cy="192" r="2.8" fill="{trace}"/>
  <circle cx="34" cy="210" r="3.2" fill="{purple}">
    <animate attributeName="fill" values="{purple};{cyan};{purple}" dur="2.2s" repeatCount="indefinite"/>
  </circle>
  <circle cx="72" cy="219" r="3.8" fill="{purple}">
    <animate attributeName="fill" values="{purple};{cyan};{purple}" dur="2.2s" repeatCount="indefinite"/>
    <animate attributeName="r" values="3.5;4.8;3.5" dur="1.6s" repeatCount="indefinite"/>
  </circle>
  <circle cx="24" cy="272" r="2.8" fill="{trace}"/>
  <circle cx="42" cy="300" r="3.2" fill="{purple}"/>
  <circle cx="84" cy="307" r="3.6" fill="{purple}">
    <animate attributeName="fill" values="{purple};{cyan};{purple}" dur="2.2s" repeatCount="indefinite"/>
  </circle>

  <circle cx="668" cy="192" r="2.8" fill="{trace}"/>
  <circle cx="686" cy="210" r="3.2" fill="{cyan}">
    <animate attributeName="fill" values="{cyan};{purple};{cyan}" dur="2.2s" repeatCount="indefinite"/>
  </circle>
  <circle cx="648" cy="219" r="3.8" fill="{cyan}">
    <animate attributeName="fill" values="{cyan};{purple};{cyan}" dur="2.2s" repeatCount="indefinite"/>
    <animate attributeName="r" values="3.5;4.8;3.5" dur="1.6s" repeatCount="indefinite"/>
  </circle>
  <circle cx="696" cy="272" r="2.8" fill="{trace}"/>
  <circle cx="678" cy="300" r="3.2" fill="{cyan}"/>
  <circle cx="636" cy="307" r="3.6" fill="{cyan}">
    <animate attributeName="fill" values="{cyan};{purple};{cyan}" dur="2.2s" repeatCount="indefinite"/>
  </circle>

  <!-- Circuit lines around the logo -->
  <g stroke="{trace}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">
    <path d="M360 190 V132 M346 194 V132 M374 194 V132"/>
    <path d="M360 330 V388 M346 326 V388 M374 326 V388"/>
    <path d="M302 234 H268 L244 210 H210"/>
    <path d="M298 252 H210"/>
    <path d="M300 272 H246 L224 294 H210"/>
    <path d="M306 290 H260 L236 314 H210"/>
    <path d="M418 234 H452 L476 210 H510"/>
    <path d="M422 252 H510"/>
    <path d="M420 272 H474 L496 294 H510"/>
    <path d="M414 290 H460 L484 314 H510"/>
    <path d="M402 212 L428 186 H468"/>
    <path d="M318 212 L292 186 H252"/>
  </g>
  <g stroke="url(#circuitFlow)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="22 14">
    <animate attributeName="stroke-dashoffset" values="36;0" dur="1.1s" repeatCount="indefinite"/>
    <path d="M360 190 V132"/>
    <path d="M360 330 V388"/>
    <path d="M302 234 H268 L244 210 H210"/>
    <path d="M298 252 H210"/>
    <path d="M300 272 H246 L224 294 H210"/>
    <path d="M418 234 H452 L476 210 H510"/>
    <path d="M422 252 H510"/>
    <path d="M420 272 H474 L496 294 H510"/>
    <path d="M402 212 L428 186 H468"/>
    <path d="M318 212 L292 186 H252"/>
  </g>
  <g fill="{cyan}">
    <circle cx="298" cy="252" r="3">
      <animate attributeName="fill" values="{purple};{cyan};{purple}" dur="2s" repeatCount="indefinite"/>
    </circle>
    <circle cx="422" cy="252" r="3">
      <animate attributeName="fill" values="{cyan};{purple};{cyan}" dur="2s" repeatCount="indefinite"/>
    </circle>
    <circle cx="252" cy="186" r="2.8" fill="{purple}"/>
    <circle cx="468" cy="186" r="2.8" fill="{cyan}"/>
    <circle cx="302" cy="234" r="2.8" fill="{purple}"/>
    <circle cx="418" cy="234" r="2.8" fill="{cyan}"/>
    <circle cx="300" cy="272" r="2.8" fill="{purple}"/>
    <circle cx="420" cy="272" r="2.8" fill="{cyan}"/>
  </g>

  <!-- Top-left analytics line chart card -->
  <g filter="url(#cardShadow)">
    <rect x="64" y="88" width="174" height="114" rx="12" fill="{card_bg}" stroke="{card_border}" stroke-width="1.2"/>
    <rect x="80" y="103" width="22" height="22" rx="6" fill="url(#accentBar)"/>
    <rect x="110" y="106" width="66" height="6" rx="3" fill="{muted_fill}"/>
    <rect x="110" y="116" width="44" height="5" rx="2.5" fill="{track_fill}"/>
    <path d="M82 178 L114 156 L146 164 L198 136 L220 142 V184 H82 Z" fill="url(#chartArea)"/>
    <path d="M82 178 L114 156 L146 164 L198 136" stroke="url(#accentBar)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="82" cy="178" r="3.5" fill="{cyan}"/>
    <circle cx="114" cy="156" r="3.5" fill="{purple}"/>
    <circle cx="146" cy="164" r="3.5" fill="{purple}"/>
    <circle cx="198" cy="136" r="3.5" fill="{cyan}"/>
  </g>

  <!-- Bottom-left bar + trend chart card -->
  <g filter="url(#cardShadow)">
    <rect x="64" y="320" width="174" height="114" rx="12" fill="{card_bg}" stroke="{card_border}" stroke-width="1.2"/>
    <rect x="80" y="334" width="76" height="6" rx="3" fill="{muted_fill}"/>
    <rect x="80" y="344" width="48" height="4" rx="2" fill="{track_fill}"/>
    <rect x="84" y="392" width="16" height="26" rx="3" fill="{track_fill}"/>
    <rect x="108" y="378" width="16" height="40" rx="3" fill="{muted_fill}"/>
    <rect x="132" y="384" width="16" height="34" rx="3" fill="{track_fill}"/>
    <rect x="156" y="366" width="16" height="52" rx="3" fill="{muted_fill}"/>
    <rect x="180" y="356" width="16" height="62" rx="3" fill="{muted_fill}"/>
    <path d="M92 400 L116 388 L140 394 L164 382 L188 364" stroke="url(#accentBar)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="92" cy="400" r="3" fill="{purple}"/>
    <circle cx="116" cy="388" r="3" fill="{purple}"/>
    <circle cx="164" cy="382" r="3" fill="{purple}"/>
    <circle cx="188" cy="364" r="3" fill="{cyan}"/>
  </g>

  <!-- Top-right assistant feed card -->
  <g filter="url(#cardShadow)">
    <rect x="466" y="66" width="192" height="132" rx="12" fill="{card_bg}" stroke="{card_border}" stroke-width="1.2"/>
    <circle cx="488" cy="86" r="10" fill="url(#accentBar)"/>
    <rect x="506" y="81" width="104" height="7" rx="3.5" fill="{muted_fill}"/>
    <rect x="480" y="106" width="162" height="32" rx="8" fill="{track_fill}"/>
    <rect x="490" y="114" width="128" height="5" rx="2.5" fill="{muted_fill}"/>
    <rect x="490" y="124" width="96" height="5" rx="2.5" fill="{muted_fill}"/>
    <circle cx="488" cy="156" r="7" fill="{muted_fill}"/>
    <rect x="502" y="153" width="120" height="6" rx="3" fill="{track_fill}"/>
    <circle cx="488" cy="176" r="7" fill="{muted_fill}"/>
    <rect x="502" y="173" width="92" height="6" rx="3" fill="{track_fill}"/>
  </g>

  <!-- Bottom-right chat composer card -->
  <g filter="url(#cardShadow)">
    <rect x="466" y="316" width="192" height="128" rx="12" fill="{card_bg}" stroke="{card_border}" stroke-width="1.2"/>
    <circle cx="488" cy="336" r="10" fill="url(#accentBar)"/>
    <rect x="506" y="328" width="136" height="24" rx="7" fill="{track_fill}"/>
    <rect x="516" y="337" width="98" height="5" rx="2.5" fill="{muted_fill}"/>
    <rect x="494" y="360" width="148" height="28" rx="7" fill="{track_fill}"/>
    <rect x="504" y="368" width="118" height="5" rx="2.5" fill="{muted_fill}"/>
    <rect x="504" y="377" width="84" height="4" rx="2" fill="{muted_fill}"/>
    <rect x="480" y="398" width="164" height="30" rx="15" fill="{card_bg}" stroke="{card_border}" stroke-width="1.2"/>
    <circle cx="628" cy="413" r="10" fill="url(#accentBar)"/>
    <path d="M625 410l7 3-7 3v-2.2l3.5-.8-3.5-.8V410z" fill="#FFFFFF"/>
  </g>
</svg>"""
    return f"data:image/svg+xml;base64,{base64.b64encode(svg.encode('utf-8')).decode('ascii')}"


def _splash_scene_data_uri(dark: bool) -> str:
    return _build_splash_scene_data_uri(dark)


def _splash_vars_css() -> str:
    logo_path = FRONTEND_DIR / "assets" / "bavatini-wordmark.png"
    logo_wordmark = _read_png_data_uri_raw(
        str(logo_path), logo_path.stat().st_mtime_ns
    )
    scene_light = _build_splash_scene_data_uri(dark=False)
    scene_dark = _build_splash_scene_data_uri(dark=True)
    return (
        ":root {\n"
        f'    --splash-logo: url("{logo_wordmark}");\n'
        f'    --splash-scene: url("{scene_light}");\n'
        "    --splash-grid: rgba(124, 58, 237, 0.045);\n"
        "}\n"
        ':root[data-theme="dark"], body[data-theme="dark"] {\n'
        f'    --splash-logo: url("{logo_wordmark}");\n'
        f'    --splash-scene: url("{scene_dark}");\n'
        "    --splash-grid: rgba(167, 139, 250, 0.07);\n"
        "}\n"
    )


@lru_cache(maxsize=8)
def _load_app_stylesheet_raw(
    css_path: str, css_mtime_ns: int, logo_mtime_ns: int
) -> str:
    del css_mtime_ns, logo_mtime_ns
    return f"{Path(css_path).read_text(encoding='utf-8')}\n{_splash_vars_css()}"


def _load_stylesheet(initial_theme: str) -> str:
    """Load converse.css with local splash logo, animated scene, and dark rules."""
    css_path = FRONTEND_DIR / "styles" / "converse.css"
    logo_path = FRONTEND_DIR / "assets" / "bavatini-wordmark.png"
    css = _load_app_stylesheet_raw(
        str(css_path),
        css_path.stat().st_mtime_ns,
        logo_path.stat().st_mtime_ns,
    )
    if initial_theme == "dark":
        css = css.replace(
            ':root[data-theme="dark"]',
            ':is(:root[data-theme="dark"], :root:not([data-theme]))',
        ).replace(
            'body[data-theme="dark"]',
            ':is(body[data-theme="dark"], body:not([data-theme]))',
        )
    return css


def _find_static_js_asset(static_dir: str, pattern: str) -> str | None:
    js_dir = Path(static_dir) / "static" / "js"
    if not js_dir.is_dir():
        return None
    for candidate in sorted(js_dir.glob(pattern)):
        return f"./static/js/{candidate.name}"
    return None


def _find_preload_assets(static_dir: str) -> list[str]:
    assets: list[str] = []
    for pattern in ("rehype-raw.*.js", "FormSubmitContent.*.js"):
        href = _find_static_js_asset(static_dir, pattern)
        if href:
            assets.append(href)
    return assets


def _find_rehype_raw_asset(static_dir: str) -> str | None:
    return _find_static_js_asset(static_dir, "rehype-raw.*.js")


def build_boot_css() -> str:
    """Return compact pre-paint CSS injected into <head> before React boots."""
    return (
        ":root {\n"
        "    --canvas: #F4F2F8;\n"
        "    --text: #22143D;\n"
        "    --brand-purple: #7C3AED;\n"
        "    --brand-cyan: #38BDF8;\n"
        "}\n"
        ':root[data-theme="dark"], body[data-theme="dark"] {\n'
        "    --canvas: #120E1B;\n"
        "    --text: #F5F0FF;\n"
        "    --brand-purple: #A78BFA;\n"
        "    --brand-cyan: #67D4FF;\n"
        "    color-scheme: dark;\n"
        "}\n"
        f"{_splash_vars_css()}"
        "html, body, #root, [data-testid=\"stApp\"], "
        "[data-testid=\"stAppViewContainer\"], .stMain, "
        "[data-testid=\"stAppScrollToBottomContainer\"], "
        "[data-testid=\"stMainBlockContainer\"], "
        "[data-testid=\"stBottom\"], [data-testid=\"stBottom\"] > div {\n"
        "    background: var(--canvas) !important;\n"
        "    color: var(--text) !important;\n"
        "}\n"
        "html::before, html::after {\n"
        '    content: "";\n'
        "    position: fixed;\n"
        "    pointer-events: none;\n"
        "    transition: opacity 240ms ease, visibility 240ms ease;\n"
        "}\n"
        "html::before {\n"
        "    inset: 0;\n"
        "    z-index: 999998;\n"
        "    background:\n"
        "        var(--splash-scene) no-repeat center / min(720px, 94vw) auto,\n"
        "        linear-gradient(to right, var(--splash-grid) 1px, transparent 1px) 0 0 / 36px 36px,\n"
        "        linear-gradient(to bottom, var(--splash-grid) 1px, transparent 1px) 0 0 / 36px 36px,\n"
        "        var(--canvas);\n"
        "    animation: bavatini-splash-fallback 300ms ease 3.5s forwards;\n"
        "}\n"
        "html::after {\n"
        "    inset: 0;\n"
        "    z-index: 999999;\n"
        "    width: min(260px, 46vw);\n"
        "    height: 88px;\n"
        "    margin: auto;\n"
        "    background: linear-gradient(135deg, #A855F7 0%, var(--brand-purple) 35%, #3B82F6 68%, var(--brand-cyan) 100%);\n"
        "    -webkit-mask-image: var(--splash-logo);\n"
        "    -webkit-mask-repeat: no-repeat;\n"
        "    -webkit-mask-position: center;\n"
        "    -webkit-mask-size: contain;\n"
        "    mask-image: var(--splash-logo);\n"
        "    mask-repeat: no-repeat;\n"
        "    mask-position: center;\n"
        "    mask-size: contain;\n"
        "    animation: bavatini-logo-pulse 1.2s ease-in-out infinite, bavatini-splash-fallback 300ms ease 3.5s forwards;\n"
        "}\n"
        'html[data-bavatini-ready="true"]::before, '
        'html[data-bavatini-ready="true"]::after {\n'
        "    opacity: 0;\n"
        "    visibility: hidden;\n"
        "    animation: none;\n"
        "}\n"
        "[data-testid=\"stSkeleton\"] {\n"
        "    display: none !important;\n"
        "    visibility: hidden !important;\n"
        "    opacity: 0 !important;\n"
        "}\n"
        "#MainMenu, [data-testid=\"stMainMenu\"], footer, "
        "[data-testid=\"stAppDeployButton\"], .stAppDeployButton, "
        ".stDeployButton, [data-testid=\"stToolbarActionButton\"] {\n"
        "    display: none !important;\n"
        "}\n"
        'html:not([data-bavatini-ready="true"]) [data-testid="stHeader"], '
        'html:not([data-bavatini-ready="true"]) [data-testid="stToolbar"], '
        'html:not([data-bavatini-ready="true"]) [data-testid="stStatusWidget"], '
        'html:not([data-bavatini-ready="true"]) .st-key-theme_toggle_toolbar, '
        'html:not([data-bavatini-ready="true"]) .st-key-open_upload_popup, '
        'html:not([data-bavatini-ready="true"]) .st-key-specialist_selector_toolbar, '
        'html:not([data-bavatini-ready="true"]) .st-key-specialist_selector_menu, '
        'html:not([data-bavatini-ready="true"]) [data-testid="stBottom"], '
        'html:not([data-bavatini-ready="true"]) [data-testid="stSidebar"], '
        'html:not([data-bavatini-ready="true"]) [data-testid="stSidebarCollapsedControl"], '
        'html:not([data-bavatini-ready="true"]) [data-testid="stExpandSidebarButton"] {\n'
        "    opacity: 0 !important;\n"
        "    visibility: hidden !important;\n"
        "    pointer-events: none !important;\n"
        "}\n"
        "@keyframes bavatini-logo-pulse {\n"
        "    0%, 100% { opacity: 0.78; transform: scale(0.97); filter: drop-shadow(0 0 12px rgba(124, 58, 237, 0.25)); }\n"
        "    50% { opacity: 1; transform: scale(1.04); filter: drop-shadow(0 0 24px rgba(56, 189, 248, 0.45)); }\n"
        "}\n"
        "@keyframes bavatini-splash-fallback {\n"
        "    to { opacity: 0; visibility: hidden; }\n"
        "}\n"
        "@media (prefers-reduced-motion: reduce) {\n"
        "    html::before, html::after { transition: none; animation: none; }\n"
        "}\n"
    )


def _safe_style_content(css: str) -> str:
    return css.replace("</style", "<\\/style").replace("</STYLE", "<\\/STYLE")


def _safe_script_content(js: str) -> str:
    return js.replace("</script", "<\\/script").replace("</SCRIPT", "<\\/SCRIPT")


def build_browser_bridge_script(api_url: str = API_URL) -> str:
    """Return host-document JavaScript bridge (no iframe, no window.parent)."""
    return build_bridge_js(api_url, iframe_mode=False)


def build_boot_html(initial_theme: str = "light") -> str:
    """Build Streamlit's index.html with pre-paint boot CSS, app CSS, and bridge JS."""
    theme = "dark" if initial_theme == "dark" else "light"
    static_dir = file_util.get_static_dir()
    html = (Path(static_dir) / "index.html").read_text(encoding="utf-8")
    favicon_path = FRONTEND_DIR / "assets" / "favicon_io" / "favicon-32x32.png"
    favicon_data_uri = _read_png_data_uri_raw(
        str(favicon_path), favicon_path.stat().st_mtime_ns
    )
    preload_hrefs = _find_preload_assets(static_dir)
    preload_tag = "".join(
        f'<link rel="modulepreload" href="{href}" crossorigin />\n    '
        for href in preload_hrefs
    )
    boot_js = (
        "(function(){"
        "var theme=document.documentElement.dataset.theme||'light';"
        "try{"
        "var stored=window.localStorage.getItem('bavatini-theme');"
        "if(stored==='dark'||stored==='light')theme=stored;"
        "}catch(_e){}"
        "document.documentElement.dataset.theme=theme;"
        "document.cookie='bavatini-theme='+theme+'; path=/; max-age=31536000; SameSite=Lax';"
        "try{"
        "var savedChatId=window.localStorage.getItem('bavatini-active-chat');"
        "var url=new URL(window.location.href);"
        "if(savedChatId&&!url.searchParams.has('chat_id')){"
        "url.searchParams.set('chat_id',savedChatId);"
        "window.history.replaceState(null,'',url);"
        "}"
        "}catch(_e){}"
        "window.setTimeout(function(){"
        "document.documentElement.dataset.bavatiniReady='true';"
        "},3500);"
        "})();"
    )
    head_injection = (
        f"{preload_tag}"
        f'<script id="bavatini-boot-js">{_safe_script_content(boot_js)}</script>\n    '
        f'<style id="bavatini-boot-css">{_safe_style_content(build_boot_css())}</style>\n  '
    )
    css_path = FRONTEND_DIR / "styles" / "converse.css"
    logo_path = FRONTEND_DIR / "assets" / "bavatini-wordmark.png"
    app_css = _load_app_stylesheet_raw(
        str(css_path),
        css_path.stat().st_mtime_ns,
        logo_path.stat().st_mtime_ns,
    )
    body_injection = (
        f'\n    <style id="bavatini-app-css">{_safe_style_content(app_css)}</style>'
        f'\n    <script id="bavatini-bridge-js">{_safe_script_content(build_browser_bridge_script(API_URL))}</script>\n  '
    )
    html = html.replace('<html lang="en">', f'<html lang="en" data-theme="{theme}">', 1)
    html = html.replace("<title>Streamlit</title>", "<title>Bavatini - Let's Talk</title>", 1)
    html = html.replace(
        '<link rel="shortcut icon" href="./favicon.png" />',
        f'<link id="bavatini-favicon" rel="icon" type="image/png" href="{favicon_data_uri}" />',
        1,
    )
    html = html.replace("</head>", f"{head_injection}</head>", 1)
    html = html.replace(
        "<body>",
        f'<body data-theme="{theme}"><script>document.body.dataset.theme=document.documentElement.dataset.theme||\'light\';</script>',
        1,
    )
    html = html.replace("</body>", f"{body_injection}</body>", 1)
    return html


def configure_page() -> None:
    st.set_page_config(
        page_title="Bavatini - Let's Talk",
        page_icon=FRONTEND_DIR / "assets" / "favicon_io" / "favicon-32x32.png",
        layout="wide",
        initial_sidebar_state=_initial_sidebar_state(),
    )
    if is_asgi_boot():
        return
    initial_theme = _initial_theme()
    st.markdown(
        f"<style>{_load_stylesheet(initial_theme)}</style>",
        unsafe_allow_html=True,
    )
    favicon_path = FRONTEND_DIR / "assets" / "favicon_io" / "favicon-32x32.png"
    favicon_data_uri = load_png_data_uri(str(favicon_path))
    components.html(
        f"""
        <script>
        (function() {{
            const parentWin = window.parent;
            const theme = parentWin.localStorage.getItem('bavatini-theme') === 'dark'
                ? 'dark' : 'light';
            parentWin.document.documentElement.dataset.theme = theme;
            if (parentWin.document.body) parentWin.document.body.dataset.theme = theme;
            parentWin.document.cookie = `bavatini-theme=${{theme}}; path=/; max-age=31536000; SameSite=Lax`;
            const favicon = parentWin.document.getElementById('bavatini-favicon')
                || parentWin.document.createElement('link');
            favicon.id = 'bavatini-favicon';
            favicon.rel = 'icon';
            favicon.type = 'image/png';
            favicon.href = '{favicon_data_uri}';
            parentWin.document.head.appendChild(favicon);
            const savedChatId = parentWin.localStorage.getItem('bavatini-active-chat');
            const url = new URL(parentWin.location.href);
            if (savedChatId && !url.searchParams.has('chat_id')) {{
                url.searchParams.set('chat_id', savedChatId);
                parentWin.location.replace(url);
            }}
            parentWin.__bavatiniReady?.();
        }})();
        </script>
        """,
        height=0,
    )


def render_browser_bridge() -> None:
    active_chat_id = st.session_state.current_chat_id or ""
    active_specialist = (
        st.session_state.get("selected_specialist_label")
        if hasattr(st.session_state, "get")
        else getattr(st.session_state, "selected_specialist_label", None)
    ) or "General Assistant"
    if active_chat_id:
        st.query_params["chat_id"] = active_chat_id
    else:
        st.query_params.pop("chat_id", None)
    if is_asgi_boot():
        st.markdown(
            f'<span class="bavatini-bridge-state" '
            f'data-active-chat-id="{escape(active_chat_id, quote=True)}" '
            f'data-active-specialist="{escape(active_specialist, quote=True)}" '
            f'aria-hidden="true"></span>',
            unsafe_allow_html=True,
        )
        return
    script = build_bridge_js(
        API_URL,
        iframe_mode=True,
        active_chat_id=active_chat_id,
        active_specialist=active_specialist,
    )
    components.html(f"<script>{_safe_script_content(script)}</script>", height=0)
