"""Specialist agent selector dropdown for the top-right toolbar."""

import streamlit as st

DEFAULT_SPECIALIST_ID = "general"
DEFAULT_SPECIALIST_NAME = "General Assistant"

SPECIALIST_AGENTS: tuple[dict[str, object], ...] = (
    {"id": DEFAULT_SPECIALIST_ID, "label": DEFAULT_SPECIALIST_NAME, "enabled": True},
    {"id": "finance", "label": "Finance Assistant", "enabled": True},
    {"id": "project", "label": "Project Assistant", "enabled": False},
    {"id": "product", "label": "Product Assistant", "enabled": False},
    {"id": "marketing", "label": "Marketing Assistant", "enabled": False},
)
_SPECIALISTS_BY_ID = {str(item["id"]): item for item in SPECIALIST_AGENTS}


def list_specialists() -> list[dict[str, object]]:
    """Return enabled assistants first, followed by disabled functional assistants."""
    return [dict(item) for item in SPECIALIST_AGENTS]


def get_specialist_by_id(specialist_id: str | None) -> dict[str, object] | None:
    """Return the matching enabled specialist, or None if unknown or disabled."""
    if not isinstance(specialist_id, str):
        return None
    item = _SPECIALISTS_BY_ID.get(specialist_id.strip())
    if not item or not bool(item.get("enabled")):
        return None
    return dict(item)


def get_active_specialist() -> dict[str, object]:
    """Return the active enabled specialist from session state."""
    matched = get_specialist_by_id(st.session_state.get("selected_specialist_id"))
    return matched if matched is not None else dict(SPECIALIST_AGENTS[0])


def render_specialist_selector() -> None:
    """Render the top-right bot button and optional floating specialist menu."""
    active = get_active_specialist()
    with st.container(key="specialist_selector_toolbar"):
        if st.button("Bot", key="toggle_specialist_menu"):
            next_open = not st.session_state.get("specialist_menu_open", False)
            st.session_state.specialist_menu_open = next_open
            if next_open:
                st.session_state.knowledge_upload_open = False
            st.rerun()

    if not st.session_state.get("specialist_menu_open", False):
        return

    with st.container(key="specialist_selector_menu"):
        st.markdown(
            '<div class="specialist-menu-header">'
            '<span class="specialist-menu-title">Specialist Agent</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        for option in list_specialists():
            option_id = str(option["id"])
            option_label = str(option["label"])
            is_enabled = bool(option["enabled"])
            is_active = option_id == active["id"]
            if st.button(
                option_label,
                key=f"specialist_opt_{option_id}",
                type="primary" if is_active else "secondary",
                disabled=not is_enabled,
                use_container_width=True,
            ):
                if not is_enabled:
                    continue
                st.session_state.specialist_menu_open = False
                if option_id != active["id"]:
                    from src.frontend.components.state import stop_request

                    if st.session_state.get("active_request"):
                        stop_request()
                    st.session_state.messages = []
                    st.session_state.current_chat_id = None
                    st.session_state.pending_question = None
                    st.session_state.pending_category = None
                    st.session_state.chat_error = None
                    st.session_state.editing_chat_id = None
                    st.session_state.editing_chat_error = None
                    st.query_params.pop("chat_id", None)
                    st.session_state.selected_specialist_id = option_id
                    st.session_state.selected_specialist_label = option_label
                st.rerun()
