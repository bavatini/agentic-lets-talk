"""Shared Streamlit state and chat persistence operations."""

import sqlite3

import streamlit as st

from src.api import chat_history
from src.frontend.components.ui import issue_logger, request_store


def history_call(action, *args):
    try:
        return action(*args)
    except (sqlite3.Error, OSError, ValueError) as exc:
        issue_logger.error("Chat history operation failed: %s", type(exc).__name__)
        st.error("Unable to access chat history. Check that the data folder is writable.")
        st.stop()


def initialize_state() -> None:
    history_call(chat_history.initialize)
    defaults = {
        "messages": [],
        "pending_question": None,
        "pending_category": None,
        "chat_error": None,
        "chat_notice": None,
        "request_in_progress": False,
        "active_request": None,
        "ui_theme": None,
        "selected_specialist_id": "general",
        "selected_specialist_label": "General Assistant",
        "specialist_menu_open": False,
        "editing_chat_id": None,
        "editing_chat_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "current_chat_id" not in st.session_state:
        st.session_state.current_chat_id = st.query_params.get("chat_id") or None
        if st.session_state.current_chat_id:
            from src.frontend.components.specialist import get_specialist_by_id

            chat_specialist_id = history_call(
                chat_history.get_chat_specialist, st.session_state.current_chat_id
            )
            matched = get_specialist_by_id(chat_specialist_id)
            if matched is not None:
                st.session_state.selected_specialist_id = matched["id"]
                st.session_state.selected_specialist_label = matched["label"]
        if any(message["role"] == "user" for message in st.session_state.messages):
            active_specialist_id = (
                st.session_state.get("selected_specialist_id") or "general"
            )
            st.session_state.current_chat_id = history_call(
                chat_history.create_chat,
                st.session_state.messages,
                active_specialist_id,
            )
    if st.session_state.current_chat_id:
        existing_chat = history_call(
            chat_history.get_chat, st.session_state.current_chat_id
        )
        if existing_chat is None:
            st.session_state.current_chat_id = None
            st.session_state.messages = []
            st.query_params.pop("chat_id", None)
        else:
            st.query_params["chat_id"] = st.session_state.current_chat_id
            st.session_state.messages = history_call(
                chat_history.load_messages, st.session_state.current_chat_id
            )


def save_message(message: dict) -> None:
    if st.session_state.current_chat_id is None:
        active_specialist_id = (
            st.session_state.get("selected_specialist_id") or "general"
        )
        st.session_state.current_chat_id = history_call(
            chat_history.create_chat, [message], active_specialist_id
        )
    else:
        history_call(
            chat_history.append_message,
            st.session_state.current_chat_id,
            message,
        )
    st.session_state.messages.append(message)


def stop_request() -> None:
    request_id = st.session_state.active_request
    request = request_store().get(request_id) if request_id else None
    if request:
        request["cancelled"].set()
    st.session_state.active_request = None
    st.session_state.request_in_progress = False
    st.session_state.chat_error = "Response stopped."
