"""
Streamlit ASGI entry point.
Run with: streamlit run src/frontend/index.py
"""

import os
import sys
from pathlib import Path

from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, Response
from starlette.routing import Route
from streamlit.runtime.scriptrunner_utils.script_run_context import (
    get_script_run_ctx,
)
from streamlit.starlette import App

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.frontend.app import render_app
from src.frontend.components.ui import build_boot_html

FONTS_DIR = Path(__file__).resolve().parent / "assets" / "fonts"


async def _serve_boot_html(request: Request) -> HTMLResponse:
    theme = "dark" if request.cookies.get("bavatini-theme") == "dark" else "light"
    return HTMLResponse(
        build_boot_html(theme),
        headers={"Cache-Control": "no-cache"},
    )


async def _serve_font(request: Request) -> Response:
    filename = request.path_params.get("filename", "")
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or not filename.endswith(".woff2")
    ):
        return Response(status_code=404)
    fonts_root = FONTS_DIR.resolve()
    font_path = (FONTS_DIR / filename).resolve()
    try:
        font_path.relative_to(fonts_root)
    except ValueError:
        return Response(status_code=404)
    if not font_path.is_file():
        return Response(status_code=404)
    return FileResponse(
        font_path,
        media_type="font/woff2",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


def build_boot_routes() -> list[Route]:
    return [
        Route("/", _serve_boot_html, methods=["GET", "HEAD"]),
        Route("/index.html", _serve_boot_html, methods=["GET", "HEAD"]),
        Route("/bavatini-fonts/{filename:str}", _serve_font, methods=["GET", "HEAD"]),
    ]


if get_script_run_ctx() is not None:
    render_app()
else:
    os.environ["BAVATINI_ASGI_BOOT"] = "1"
    app = App(
        Path(__file__).resolve().with_name("app.py"),
        routes=build_boot_routes(),
    )
