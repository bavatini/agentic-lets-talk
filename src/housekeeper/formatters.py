"""Markdown response formatters for Housekeeper audit, preview, and execution reports."""

from __future__ import annotations

from src.housekeeper.parser import (
    _MAX_DISPLAY_ITEMS,
    _SCOPE_LABELS_EN,
    _SCOPE_LABELS_VI,
    _format_bytes,
    _short_ts,
    _truncate,
)


def format_audit_markdown(
    report: dict,
    vi: bool,
    heading: str | None = None,
) -> str:
    scope_labels = _SCOPE_LABELS_VI if vi else _SCOPE_LABELS_EN
    scope_name = scope_labels.get(report["scope"], report["scope"])
    lines: list[str] = []
    if heading:
        lines.append(f"**{heading}**")
    else:
        lines.append(
            f"**Kiểm tra dọn dẹp (Housekeeper) — {scope_name}**"
            if vi
            else f"**Housekeeper Audit — {scope_name}**"
        )

    totals = report["totals"]
    if vi:
        lines.append("| Phạm vi | Số lượng | Dung lượng |")
        lines.append("| --- | --- | --- |")
    else:
        lines.append("| Scope | Items | Size |")
        lines.append("| --- | --- | --- |")
    for key in ("records", "pending_imports", "rejected_imports", "orphans", "chats", "logs", "cache"):
        stat = totals.get(key) or {"count": 0, "bytes": 0}
        lines.append(
            f"| {scope_labels[key]} | {stat['count']} | {_format_bytes(stat['bytes'])} |"
        )

    candidates = report["candidates"]
    if candidates:
        shown = candidates[:_MAX_DISPLAY_ITEMS]
        lines.append("")
        lines.append(
            f"**Mục cũ nhất phù hợp ({report['matched_count']} mục, ~{_format_bytes(report['reclaimable_bytes'])})**"
            if vi
            else f"**Oldest matching items ({report['matched_count']} total, ~{_format_bytes(report['reclaimable_bytes'])})**"
        )
        if vi:
            lines.append("| Thời gian | Loại | Mục | Danh mục | Dung lượng |")
            lines.append("| --- | --- | --- | --- | --- |")
        else:
            lines.append("| Timestamp | Scope | Item | Category | Size |")
            lines.append("| --- | --- | --- | --- | --- |")
        for item in shown:
            cat = item.get("category") or "-"
            lines.append(
                f"| {_short_ts(item.get('timestamp'))} | {item['scope']} | "
                f"{_truncate(str(item.get('label', '')), 48)} | {cat} | "
                f"{_format_bytes(int(item.get('size_bytes') or 0))} |"
            )
        remaining = len(candidates) - len(shown)
        if remaining > 0:
            lines.append(
                f"*... và {remaining} mục khác.*"
                if vi
                else f"*... and {remaining} more item(s).*"
            )
    else:
        lines.append("")
        lines.append(
            "Không tìm thấy mục nào phù hợp với điều kiện lọc."
            if vi
            else "No items matched the requested filters."
        )

    skipped = int(report.get("skipped_active_chats") or 0)
    if skipped > 0:
        lines.append("")
        lines.append(
            f"*Lưu ý: Đã bảo vệ {skipped} cuộc trò chuyện đang hoạt động gần đây.*"
            if vi
            else f"*Note: Protected {skipped} recently active chat(s) from cleanup.*"
        )

    lines.append("")
    lines.append("Source: [housekeeper]")
    return "\n".join(lines)


def wrap_response(
    answer: str,
    options: list[dict] | None = None,
    ok: bool = True,
    deleted_chat_ids: list[str] | None = None,
    deleted_chats: list[dict] | None = None,
) -> dict:
    return {
        "answer": answer,
        "sources": ["housekeeper"],
        "source_links": {},
        "clarification_options": (options or [])[:6],
        "deleted_chat_ids": list(deleted_chat_ids or []),
        "deleted_chats": list(deleted_chats or []),
        "ok": ok,
        "confidence": 1.0 if ok else 0.0,
        "fast_path": True,
    }


def format_unbounded_options(scope: str, vi: bool, active_chat_id: str | None) -> list[dict]:
    if scope == "chats":
        options = [
            {
                "label": "Xóa 1 cuộc trò chuyện cũ nhất" if vi else "Clean oldest 1 conversation",
                "question": "Xóa 1 cuộc trò chuyện cũ nhất" if vi else "Clean oldest 1 conversation",
            },
            {
                "label": "Xóa 3 cuộc trò chuyện cũ nhất" if vi else "Clean oldest 3 conversations",
                "question": "Xóa 3 cuộc trò chuyện cũ nhất" if vi else "Clean oldest 3 conversations",
            },
            {
                "label": "Xóa cuộc trò chuyện cũ hơn 7 ngày" if vi else "Clean conversations older than 7 days",
                "question": "Xóa cuộc trò chuyện cũ hơn 7 ngày" if vi else "Clean conversations older than 7 days",
            },
        ]
        if active_chat_id:
            options.append(
                {
                    "label": "Xóa cuộc trò chuyện này" if vi else "Delete this conversation",
                    "question": "Xóa cuộc trò chuyện này" if vi else "Delete this conversation",
                }
            )
        return options
    if scope == "logs":
        return [
            {
                "label": "Dọn nhật ký cũ hơn 30 ngày" if vi else "Clean logs older than 30 days",
                "question": "Dọn nhật ký cũ hơn 30 ngày" if vi else "Clean logs older than 30 days",
            },
            {
                "label": "Dọn nhật ký giữ lại 100 dòng mới nhất" if vi else "Clean logs keep latest 100",
                "question": "Dọn nhật ký giữ lại 100 dòng mới nhất" if vi else "Clean logs keep latest 100",
            },
        ]
    return [
        {
            "label": "Xóa 1 bản ghi cũ nhất" if vi else "Clean oldest 1 record",
            "question": "Xóa 1 bản ghi cũ nhất" if vi else "Clean oldest 1 record",
        },
        {
            "label": "Xóa 3 bản ghi cũ nhất" if vi else "Clean oldest 3 records",
            "question": "Xóa 3 bản ghi cũ nhất" if vi else "Clean oldest 3 records",
        },
        {
            "label": "Xóa bản ghi cũ hơn 30 ngày" if vi else "Clean records older than 30 days",
            "question": "Xóa bản ghi cũ hơn 30 ngày" if vi else "Clean records older than 30 days",
        },
        {
            "label": "Dọn tệp tải lên mồ côi" if vi else "Clean orphan uploads",
            "question": "Dọn tệp mồ côi" if vi else "Clean orphan uploads",
        },
    ]
