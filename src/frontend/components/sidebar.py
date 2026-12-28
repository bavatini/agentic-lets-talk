"""Conversation and theme sidebar."""

from datetime import datetime
from html import escape

import streamlit as st

from src.api import chat_history
from src.frontend.components.specialist import get_active_specialist
from src.frontend.components.state import history_call, stop_request
from src.frontend.components.ui import FRONTEND_DIR, load_png_data_uri


def _clear_chat_rename_state(input_key: str | None = None) -> None:
    st.session_state.editing_chat_id = None
    st.session_state.editing_chat_error = None
    if input_key:
        st.session_state.pop(input_key, None)


def _render_chat_rename_form(chat_id: str, current_title: str) -> None:
    input_key = f"rename_input_{chat_id}"
    if input_key not in st.session_state:
        st.session_state[input_key] = current_title
    with st.form(
        key=f"rename_form_{chat_id}",
        border=False,
        enter_to_submit=True,
    ):
        with st.container(
            key=f"chat_edit_row_{chat_id}",
            horizontal=True,
            vertical_alignment="center",
        ):
            draft = st.text_input(
                "Edit conversation title",
                key=input_key,
                max_chars=chat_history.MAX_CHAT_TITLE_LENGTH,
                placeholder="Conversation title",
                label_visibility="collapsed",
            )
            save_clicked = st.form_submit_button(
                "Save",
                key=f"save_title_{chat_id}",
                type="primary",
            )
            cancel_clicked = st.form_submit_button(
                "Cancel",
                key=f"cancel_title_{chat_id}",
                type="secondary",
            )
    if st.session_state.get("editing_chat_error"):
        st.markdown(
            f'<div class="chat-rename-error">'
            f'{escape(str(st.session_state.editing_chat_error))}</div>',
            unsafe_allow_html=True,
        )
    if cancel_clicked:
        _clear_chat_rename_state(input_key)
        st.rerun()
    if save_clicked:
        cleaned = " ".join(str(draft or "").split())[
            : chat_history.MAX_CHAT_TITLE_LENGTH
        ]
        if not cleaned:
            st.session_state.editing_chat_error = "Title cannot be empty."
            st.rerun()
        if cleaned != current_title:
            history_call(chat_history.update_chat_title, chat_id, cleaned)
        _clear_chat_rename_state(input_key)
        st.rerun()


def render_sidebar() -> None:
    with st.sidebar:
        logo_light = FRONTEND_DIR / "assets" / "bavatini-logo.png"
        logo_dark = FRONTEND_DIR / "assets" / "bavatini-logo-white.png"
        st.markdown(
            '<div class="brand-logo-wrap">'
            f'<img class="brand-logo-light" src="{load_png_data_uri(str(logo_light))}" alt="Bavatini">'
            f'<img class="brand-logo-dark" src="{load_png_data_uri(str(logo_dark))}" alt="Bavatini">'
            "</div>",
            unsafe_allow_html=True,
        )
        search = st.text_input(
            "Find a conversation",
            placeholder="Find a conversation",
            label_visibility="collapsed",
        )
        active_specialist = get_active_specialist()
        chats = history_call(chat_history.list_chats, active_specialist["id"])
        st.markdown(
            '<div class="chat-list-heading">'
            f"<span>My conversations ({len(chats)})</span></div>",
            unsafe_allow_html=True,
        )
        matching_chats = sorted(
            (
                chat
                for chat in chats
                if search.casefold() in chat["title"].casefold()
            ),
            key=lambda chat: datetime.fromisoformat(chat["updated_at"]).timestamp(),
            reverse=True,
        )
        if not matching_chats:
            empty_text = (
                "No matching conversations"
                if search
                else "No conversations yet"
            )
            st.markdown(
                f'<div class="chat-list-empty">{empty_text}</div>',
                unsafe_allow_html=True,
            )
        with st.container(key="chat_history_container"):
            if st.session_state.get("editing_chat_id") not in {
                chat["id"] for chat in chats
            }:
                _clear_chat_rename_state()
            for chat in matching_chats:
                title = " ".join(chat["title"].split())
                updated = (
                    datetime.fromisoformat(chat["updated_at"])
                    .astimezone()
                    .strftime("%b %d, %Y · %H:%M:%S")
                )
                is_active = chat["id"] == st.session_state.current_chat_id
                is_editing = chat["id"] == st.session_state.get("editing_chat_id")
                if is_editing:
                    _render_chat_rename_form(chat["id"], title)
                    continue
                with st.container(
                    key=f'chat_row_{chat["id"]}',
                    horizontal=True,
                    vertical_alignment="center",
                ):
                    if st.button(
                        f"{title}  \n*{updated}*",
                        key=f'history_{chat["id"]}',
                        type="primary" if is_active else "secondary",
                        disabled=is_active,
                        use_container_width=True,
                    ):
                        if not is_active:
                            if st.session_state.active_request:
                                stop_request()
                            st.session_state.current_chat_id = chat["id"]
                            st.session_state.pending_question = None
                            st.session_state.pending_category = None
                            st.session_state.chat_error = None
                            st.session_state.knowledge_upload_open = False
                            st.session_state.specialist_menu_open = False
                            _clear_chat_rename_state()
                            st.rerun()
                    if st.button(
                        "Edit",
                        key=f'edit_title_{chat["id"]}',
                        type="secondary",
                    ):
                        st.session_state.editing_chat_id = chat["id"]
                        st.session_state.editing_chat_error = None
                        st.session_state[f'rename_input_{chat["id"]}'] = title
                        st.session_state.specialist_menu_open = False
                        st.rerun()
        with st.container(key="sidebar_footer"):
            if st.button(
                "New conversation",
                use_container_width=True,
                key="new_chat",
            ):
                if st.session_state.active_request:
                    stop_request()
                st.session_state.messages = []
                st.session_state.current_chat_id = None
                st.session_state.pending_question = None
                st.session_state.pending_category = None
                st.session_state.chat_error = None
                st.session_state.knowledge_upload_open = False
                st.session_state.specialist_menu_open = False
                _clear_chat_rename_state()
                st.query_params.pop("chat_id", None)
                st.rerun()
            st.markdown(
                '<div class="sidebar-copyright">'
                "Copyright © 2026 - All Right Reserved."
                "</div>",
                unsafe_allow_html=True,
            )

    with st.container(key="theme_toggle_toolbar"):
        st.button(
            "◐",
            key="toggle_theme",
        )
