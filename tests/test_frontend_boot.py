import os
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from starlette.applications import Starlette
from starlette.testclient import TestClient
from streamlit.web.server.app_discovery import discover_asgi_app

from src.frontend import index as frontend_index
from src.frontend.components import ui

ROOT = Path(__file__).resolve().parents[1]


class FrontendBootTests(unittest.TestCase):
    def test_index_is_discovered_as_asgi_app(self):
        result = discover_asgi_app(ROOT / "src" / "frontend" / "index.py")
        self.assertTrue(result.is_asgi_app)
        self.assertEqual(result.import_string, "index:app")

    def test_config_toml_sets_viewer_toolbar_and_bavatini_themes(self):
        config_path = ROOT / ".streamlit" / "config.toml"
        data = tomllib.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(data["client"]["toolbarMode"], "viewer")
        self.assertEqual(data["theme"]["light"]["backgroundColor"], "#F4F2F8")
        self.assertEqual(data["theme"]["dark"]["backgroundColor"], "#120E1B")

    def test_boot_html_route_light_and_dark_cookies(self):
        test_app = Starlette(routes=frontend_index.build_boot_routes())
        client = TestClient(test_app)
        dark_client = TestClient(test_app, cookies={"bavatini-theme": "dark"})

        for route in ("/", "/index.html"):
            light_resp = client.get(route)
            self.assertEqual(light_resp.status_code, 200)
            self.assertEqual(light_resp.headers.get("cache-control"), "no-cache")
            light_html = light_resp.text
            self.assertIn("<title>Bavatini - Let's Talk</title>", light_html)
            self.assertNotIn("<title>Bavatini</title>", light_html)
            self.assertIn('id="bavatini-favicon"', light_html)
            self.assertRegex(
                light_html,
                r'<link rel="modulepreload" href="\./static/js/FormSubmitContent\.[^"]+\.js" crossorigin />',
            )
            self.assertIn('<html lang="en" data-theme="light">', light_html)
            self.assertIn('<body data-theme="light">', light_html)

            head_end = light_html.index("</head>")
            boot_css_pos = light_html.index('<style id="bavatini-boot-css">')
            self.assertLess(boot_css_pos, head_end)
            boot_css_end = light_html.index("</style>", boot_css_pos)
            boot_css = light_html[boot_css_pos:boot_css_end]
            for token in (
                "#F4F2F8",
                "#120E1B",
                '[data-testid="stSkeleton"]',
                '[data-testid="stAppDeployButton"]',
                '[data-testid="stMainMenu"]',
                "html::before",
                "html::after",
            ):
                self.assertIn(token, boot_css)
            self.assertNotIn("#0e1117", boot_css.lower())

            root_pos = light_html.index('<div id="root"></div>')
            app_css_pos = light_html.index('<style id="bavatini-app-css">')
            bridge_js_pos = light_html.index('<script id="bavatini-bridge-js">')
            self.assertGreater(app_css_pos, root_pos)
            self.assertGreater(bridge_js_pos, root_pos)

            dark_resp = dark_client.get(route)
            self.assertEqual(dark_resp.status_code, 200)
            self.assertIn('<html lang="en" data-theme="dark">', dark_resp.text)
            self.assertIn('<body data-theme="dark">', dark_resp.text)

    def test_toolbar_control_css_audit(self):
        css = (ROOT / "src" / "frontend" / "styles" / "converse.css").read_text(
            encoding="utf-8"
        )
        for token in (
            "[data-testid=\"stToolbar\"] > div",
            "flex: 1 1 auto;",
            "min-width: 0;",
            "width: auto;",
            '[data-testid="stSkeleton"]',
            "display: none !important;",
            '#MainMenu,\n[data-testid="stMainMenu"]',
            "pointer-events: none !important;",
            "pointer-events: auto !important;",
            "--icon-account:",
            ".st-key-specialist_selector_toolbar",
            ".st-key-specialist_selector_menu",
            "right: 20px !important;",
            ".st-key-theme_toggle_toolbar",
            ".st-key-open_upload_popup",
            "right: 66px !important;",
            "right: 112px !important;",
            "z-index: 2100 !important;",
            '[data-testid="stExpandSidebarButton"]',
        ):
            self.assertIn(token, css)
        self.assertIn(
            '[data-testid="stLayoutWrapper"]:has(> .st-key-specialist_selector_toolbar),\n'
            '[data-testid="stLayoutWrapper"]:has(> .st-key-specialist_selector_menu),\n'
            '[data-testid="stElementContainer"]:has(> .st-key-specialist_selector_toolbar),\n'
            '[data-testid="stElementContainer"]:has(> .st-key-specialist_selector_menu) {\n'
            "    display: contents !important;\n"
            "}",
            css,
        )
        wrapper_block_start = css.index(
            '[data-testid="stLayoutWrapper"]:has(> .st-key-specialist_selector_toolbar),'
        )
        wrapper_block_end = css.index("}", wrapper_block_start)
        wrapper_block = css[wrapper_block_start:wrapper_block_end]
        self.assertNotIn("width: 0", wrapper_block)
        self.assertNotIn("position: fixed", wrapper_block)

    def test_asgi_boot_skips_markdown_style_and_components_html(self):
        fake_session_state = type("State", (), {"current_chat_id": "chat-123"})()
        fake_query_params = {}
        with patch.dict(os.environ, {"BAVATINI_ASGI_BOOT": "1"}), \
             patch.object(ui.st, "set_page_config") as mock_page_config, \
             patch.object(ui.st, "markdown") as mock_markdown, \
             patch.object(ui.components, "html") as mock_components_html, \
             patch.object(ui.st, "session_state", fake_session_state), \
             patch.object(ui.st, "query_params", fake_query_params):
            ui.configure_page()
            mock_page_config.assert_called_once()
            mock_markdown.assert_not_called()
            mock_components_html.assert_not_called()

            ui.render_browser_bridge()
            mock_components_html.assert_not_called()
            mock_markdown.assert_called_once()
            emitted_html = mock_markdown.call_args.args[0]
            self.assertIn("bavatini-bridge-state", emitted_html)
            self.assertIn('data-active-chat-id="chat-123"', emitted_html)
            self.assertEqual(fake_query_params.get("chat_id"), "chat-123")

    def test_chat_history_title_uses_single_line_ellipsis(self):
        css = (ROOT / "src" / "frontend" / "styles" / "converse.css").read_text(
            encoding="utf-8"
        )
        start = css.index(
            '[data-testid="stSidebar"] [class*="st-key-history_"] button > div,'
        )
        end = css.index(
            '[data-testid="stSidebar"] [class*="st-key-history_"] button em {',
            start,
        )
        block = css[start:end]
        for token in (
            '[data-testid="stSidebar"] [class*="st-key-history_"] button > div > span',
            "width: 100% !important;",
            "min-width: 0;",
            "overflow: hidden;",
            "white-space: nowrap;",
            "text-overflow: ellipsis;",
        ):
            self.assertIn(token, block)

    def test_bridge_script_closes_specialist_menu_on_unfocus(self):
        script = ui.build_browser_bridge_script()
        for token in (
            "function closeSpecialistMenu()",
            "SPECIALIST_INSIDE_SELECTOR",
            "SPECIALIST_SELF_CLOSING_SELECTOR",
            "pointerdown",
            "focusin",
            "keydown",
            "Escape",
        ):
            self.assertIn(token, script)

    def test_chat_title_edit_css_and_bridge_script(self):
        css = (ROOT / "src" / "frontend" / "styles" / "converse.css").read_text(
            encoding="utf-8"
        )
        for token in (
            '[class*="st-key-edit_title_"] button::before',
            '[class*="st-key-save_title_"] button::before',
            '[class*="st-key-cancel_title_"] button::before',
            "mask-image: var(--icon-edit);",
            "mask-image: var(--icon-reuse-check);",
            "mask-image: var(--icon-close);",
            '[class*="st-key-rename_input_"] [data-baseweb="input"]::before',
            "content: none !important;",
            '[data-testid="stSidebar"] .st-key-chat_history_container [data-testid="stForm"]',
            "height: auto !important;",
            '[data-testid="stSidebar"] .st-key-chat_history_container [data-testid="stForm"] [data-testid="stAlert"]',
            "display: none !important;",
        ):
            self.assertIn(token, css)

        script = ui.build_browser_bridge_script()
        for token in (
            "Edit conversation title",
            "Save title",
            "__bavatiniRenameKeyHandler",
            '[class*="st-key-rename_input_"]',
            '[class*="st-key-chat_edit_row_"], [data-testid="stForm"]',
            '[class*="st-key-cancel_title_"] button',
        ):
            self.assertIn(token, script)

    def test_desktop_chat_layout_uses_compact_width_and_extends_table_view(self):
        css = (ROOT / "src" / "frontend" / "styles" / "converse.css").read_text(
            encoding="utf-8"
        )
        for token in (
            "--chat-max-width: clamp(620px, 46vw, 900px);",
            "--chat-composer-max-width: 100%;",
            "--chat-table-max-width:",
            "max-width: var(--chat-max-width);",
            "max-width: var(--chat-max-width) !important;",
            "max-width: var(--chat-composer-max-width);",
            '[class*="st-key-chat_table_view_"]',
            "max-width: max(100%, var(--chat-table-max-width)) !important;",
        ):
            self.assertIn(token, css)

        script = ui.build_browser_bridge_script()
        for token in ("--chat-main-width", ".stMain"):
            self.assertIn(token, script)

    def test_split_markdown_table_blocks(self):
        from src.frontend.components.converse import split_markdown_table_blocks

        plain = "Intro paragraph.\n\n- item 1\n- item 2"
        self.assertEqual(split_markdown_table_blocks(plain), [(plain, False)])
        self.assertEqual(split_markdown_table_blocks("   \n\t  "), [])

        mixed = (
            "Summary before.\n\n"
            "| Col A | Col B |\n"
            "| --- | ---: |\n"
            "| 1 | 2 |\n"
            "| 3 | 4 |\n\n"
            "Summary after."
        )
        self.assertEqual(
            split_markdown_table_blocks(mixed),
            [
                ("Summary before.", False),
                ("| Col A | Col B |\n| --- | ---: |\n| 1 | 2 |\n| 3 | 4 |", True),
                ("Summary after.", False),
            ],
        )

        multi = (
            "First:\n\n"
            "| A | B |\n"
            "| - | - |\n"
            "| 1 | 2 |\n\n"
            "Between.\n\n"
            "C | D\n"
            "--- | ---\n"
            "3 | 4\n"
        )
        self.assertEqual(
            split_markdown_table_blocks(multi),
            [
                ("First:", False),
                ("| A | B |\n| - | - |\n| 1 | 2 |", True),
                ("Between.", False),
                ("C | D\n--- | ---\n3 | 4", True),
            ],
        )

        fenced = (
            "Example:\n\n"
            "```markdown\n"
            "| A | B |\n"
            "| --- | --- |\n"
            "| 1 | 2 |\n"
            "```\n"
        )
        self.assertEqual(split_markdown_table_blocks(fenced), [(fenced, False)])

        non_tables = "Heading\n---\n\nParagraph.\n\n---\n\nEnd."
        self.assertEqual(split_markdown_table_blocks(non_tables), [(non_tables, False)])

    def test_connecting_status_uses_theme_fill_animation(self):
        css = (ROOT / "src" / "frontend" / "styles" / "converse.css").read_text(
            encoding="utf-8"
        )
        self.assertGreaterEqual(css.count("--status-connecting-gradient:"), 2)
        self.assertGreaterEqual(css.count("--status-connecting-accent:"), 2)

        label_selector = (
            '[data-testid="stStatusWidget"] [data-testid="stConnectionStatus"] label {'
        )
        label_start = css.index(label_selector)
        label_end = css.index("}", label_start)
        label_block = css[label_start:label_end]
        for token in (
            "background-image: var(--status-connecting-gradient);",
            "background-clip: text;",
            "-webkit-text-fill-color: transparent !important;",
            "animation: bavatini-connecting-fill",
        ):
            self.assertIn(token, label_block)

        self.assertIn("@keyframes bavatini-connecting-fill", css)
        self.assertIn("@keyframes bavatini-connecting-icon", css)

        svg_selector = (
            '[data-testid="stStatusWidget"] [data-testid="stConnectionStatus"] svg {'
        )
        svg_start = css.index(svg_selector)
        svg_end = css.index("}", svg_start)
        svg_block = css[svg_start:svg_end]
        self.assertIn("animation: bavatini-connecting-icon", svg_block)

        generic_svg_start = css.index('[data-testid="stStatusWidget"] svg {')
        generic_svg_end = css.index("}", generic_svg_start)
        generic_svg_block = css[generic_svg_start:generic_svg_end]
        self.assertNotIn("color: var(--brand-purple) !important;", generic_svg_block)

        reduced_start = css.index("@media (prefers-reduced-motion: reduce)")
        reduced_block = css[reduced_start:]
        reduced_label_start = reduced_block.index(label_selector)
        reduced_label_end = reduced_block.index("}", reduced_label_start)
        reduced_label_block = reduced_block[reduced_label_start:reduced_label_end]
        self.assertIn("background-image: none;", reduced_label_block)
        self.assertIn(
            "-webkit-text-fill-color: var(--brand-purple) !important;",
            reduced_label_block,
        )

    def test_sidebar_min_width_prevents_new_chat_button_wrap(self):
        css = (ROOT / "src" / "frontend" / "styles" / "converse.css").read_text(
            encoding="utf-8"
        )
        self.assertIn("--sidebar-min-width: 260px;", css)
        self.assertIn("--sidebar-min-width: min(86vw, 260px);", css)

        expanded_selector = '[data-testid="stSidebar"][aria-expanded="true"] {'
        expanded_start = css.index(expanded_selector)
        expanded_end = css.index("}", expanded_start)
        expanded_block = css[expanded_start:expanded_end]
        self.assertIn(
            "min-width: var(--sidebar-min-width) !important;",
            expanded_block,
        )

        sidebar_selector = '[data-testid="stSidebar"] {'
        sidebar_start = css.index(sidebar_selector)
        sidebar_end = css.index("}", sidebar_start)
        sidebar_block = css[sidebar_start:sidebar_end]
        self.assertNotIn("min-width:", sidebar_block)

        new_chat_p_selector = (
            '[data-testid="stSidebar"] .st-key-new_chat button '
            '[data-testid="stMarkdownContainer"] p {'
        )
        p_start = css.index(new_chat_p_selector)
        p_end = css.index("}", p_start)
        p_block = css[p_start:p_end]
        self.assertIn("white-space: nowrap;", p_block)

    def test_suggestion_icons_hidden_while_connecting(self):
        css = (ROOT / "src" / "frontend" / "styles" / "converse.css").read_text(
            encoding="utf-8"
        )
        selector = (
            'body:has([data-testid="stStatusWidget"] [data-testid="stConnectionStatus"]) '
            '[class*="st-key-sug_"] button::before {'
        )
        start = css.index(selector)
        end = css.index("}", start)
        block = css[start:end]
        self.assertIn("content: none !important;", block)
        self.assertIn("display: none !important;", block)

    def test_app_uses_poppins_font_with_vietnamese_fallback(self):
        import re

        css = (ROOT / "src" / "frontend" / "styles" / "converse.css").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("fonts.googleapis.com", css)
        self.assertNotIn("fonts.gstatic.com", css)
        self.assertIn("font-family: 'Poppins';", css)
        self.assertIn("font-family: 'Be Vietnam Pro';", css)
        self.assertIn(
            '--font-body: "Poppins", "Be Vietnam Pro",',
            css,
        )
        self.assertIn(
            '--font-display: "Poppins", "Be Vietnam Pro",',
            css,
        )

        font_files = re.findall(r'url\("/bavatini-fonts/([^"]+\.woff2)"\)', css)
        self.assertEqual(len(font_files), 18)
        fonts_dir = ROOT / "src" / "frontend" / "assets" / "fonts"
        for fname in font_files:
            fpath = fonts_dir / fname
            self.assertTrue(fpath.is_file(), f"Missing font file: {fname}")
            self.assertGreater(fpath.stat().st_size, 0)

        client = TestClient(Starlette(routes=frontend_index.build_boot_routes()))
        ok_resp = client.get("/bavatini-fonts/poppins-400-latin.woff2")
        self.assertEqual(ok_resp.status_code, 200)
        self.assertEqual(ok_resp.headers.get("content-type"), "font/woff2")
        self.assertIn("immutable", ok_resp.headers.get("cache-control", ""))

        for bad_path in (
            "/bavatini-fonts/missing.woff2",
            "/bavatini-fonts/..%2Findex.py",
        ):
            bad_resp = client.get(bad_path)
            self.assertEqual(bad_resp.status_code, 404, bad_path)

    def test_upload_button_uses_offline_svg_icon(self):
        icon_path = ROOT / "src" / "frontend" / "assets" / "icons" / "upload.svg"
        self.assertTrue(icon_path.is_file())
        svg = icon_path.read_text(encoding="utf-8")
        self.assertIn("<svg", svg)
        self.assertIn('viewBox="0 -960 960 960"', svg)

        css = (ROOT / "src" / "frontend" / "styles" / "converse.css").read_text(
            encoding="utf-8"
        )
        self.assertIn("--icon-upload:", css)
        self.assertIn(
            '[data-testid="stFileUploaderDropzone"] button [data-testid="stIconMaterial"]',
            css,
        )
        self.assertIn(
            '[data-testid="stFileUploaderDropzone"] button span:has(> [data-testid="stIconMaterial"])',
            css,
        )
        self.assertIn(
            '[data-testid="stFileUploaderDropzone"] button[aria-label="Add files"] > div',
            css,
        )
        before_selector = (
            '[data-testid="stFileUploaderDropzone"] button '
            '[data-testid="stMarkdownContainer"] p::before {'
        )
        start = css.index(before_selector)
        end = css.index("}", start)
        block = css[start:end]
        self.assertIn("mask-image: var(--icon-upload);", block)

        script = ui.build_browser_bridge_script()
        self.assertIn("upload: '↑'", script)

    def test_clarification_navigation_button_icons(self):
        from src.frontend.components.converse import _clarification_option_kind

        for label in ("Mục tiếp: 8. BẢN THUYẾT MINH", "Next: 8. Notes", "1. Mục lục"):
            self.assertEqual(_clarification_option_kind({"label": label}), "forward")
        for label in (
            "Mục trước: 6. BÁO CÁO KẾT QUẢ",
            "Phần trước (1/3)",
            "Các mục trước (1–5)",
            "Previous: 6. Results",
            "Previous part (1 of 3)",
        ):
            self.assertEqual(_clarification_option_kind({"label": label}), "back")
        for label in ("Quay lại mục lục", "Quay lại tổng quan", "Back to overview"):
            self.assertEqual(_clarification_option_kind({"label": label}), "return")

        css = (ROOT / "src" / "frontend" / "styles" / "converse.css").read_text(
            encoding="utf-8"
        )
        for token in (
            "--icon-nav-forward:",
            "--icon-nav-backward:",
            "--icon-nav-return:",
            '[class*="st-key-clarify_"] button::before',
            '[class*="st-key-clarify_back_"] button::before',
            '[class*="st-key-clarify_return_"] button::before',
            "mask-image: var(--icon-nav-forward);",
            "mask-image: var(--icon-nav-backward);",
            "mask-image: var(--icon-nav-return);",
        ):
            self.assertIn(token, css)

        icons_dir = ROOT / "src" / "frontend" / "assets" / "icons"
        for icon_name in ("nav_forward.svg", "nav_backward.svg", "nav_return.svg"):
            icon_path = icons_dir / icon_name
            self.assertTrue(icon_path.is_file(), f"Missing icon: {icon_name}")
            self.assertIn("<svg", icon_path.read_text(encoding="utf-8"))

    def test_all_css_icons_have_local_offline_svg_files(self):
        import re
        import xml.etree.ElementTree as ET

        css = (ROOT / "src" / "frontend" / "styles" / "converse.css").read_text(
            encoding="utf-8"
        )
        icon_names = re.findall(r"^\s*--icon-([a-z0-9-]+):", css, flags=re.M)
        self.assertGreaterEqual(len(icon_names), 29)
        icons_dir = ROOT / "src" / "frontend" / "assets" / "icons"
        for name in icon_names:
            svg_path = icons_dir / f"{name.replace('-', '_')}.svg"
            self.assertTrue(svg_path.is_file(), f"Missing offline SVG: {svg_path.name}")
            root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
            self.assertTrue(root.tag.endswith("svg"), f"Invalid SVG root in {svg_path.name}")

        self.assertIn(
            '[data-testid="stFileUploaderDropzone"] button[aria-label="Add files"]::before',
            css,
        )
        self.assertIn("mask-image: var(--icon-add);", css)
        self.assertIn(
            '[data-testid="stExpander"] > details > summary [data-testid="stIconMaterial"]::before',
            css,
        )
        self.assertIn("mask-image: var(--icon-chevron-right);", css)
        self.assertIn("mask-image: var(--icon-chevron-down);", css)

        script = ui.build_browser_bridge_script()
        self.assertIn("add: '+'", script)
        self.assertIn("chevron_right: '▸'", script)

    def test_dark_mode_upload_cancel_confirm_button_contrast(self):
        css = (ROOT / "src" / "frontend" / "styles" / "converse.css").read_text(
            encoding="utf-8"
        )
        inherit_anchor = (
            'body[data-theme="dark"] .st-key-knowledge_upload_drawer button p,'
        )
        self.assertIn(inherit_anchor, css)
        inherit_start = css.index(inherit_anchor)
        inherit_end = css.index("}", inherit_start)
        inherit_block = css[inherit_start:inherit_end]
        self.assertIn(
            'body[data-theme="dark"] .st-key-knowledge_upload_drawer button '
            '[data-testid="stMarkdownContainer"]',
            inherit_block,
        )
        self.assertIn("color: inherit !important;", inherit_block)

        confirm_selector = (
            'body[data-theme="dark"] .st-key-confirm_cancel_dataset_extraction button {'
        )
        confirm_start = css.index(confirm_selector)
        confirm_end = css.index("}", confirm_start)
        confirm_block = css[confirm_start:confirm_end]
        self.assertIn("border-color: var(--danger-inverse) !important;", confirm_block)
        self.assertIn("background: rgba(220, 38, 38, 0.22) !important;", confirm_block)
        self.assertIn("color: var(--danger-inverse-hover) !important;", confirm_block)
        self.assertNotIn("var(--danger-soft)", confirm_block)
        self.assertNotIn("var(--danger-strong)", confirm_block)


if __name__ == "__main__":
    unittest.main()
