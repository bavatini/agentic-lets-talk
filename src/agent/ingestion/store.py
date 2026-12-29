"""Backward-compatible module alias for src.documents.store."""

import importlib
import sys

_mod = importlib.import_module("src.documents.store")
if __name__ == "__main__":
    summary = _mod.optimize_local_storage()
    up = summary["uploads"]
    print(
        f"Uploads cleanup: removed {up['removed_files']} file(s), "
        f"reclaimed {up['reclaimed_upload_bytes'] / 1024:.1f} KB"
    )
    print(
        f"manual_uploads.sqlite3: {up['db_bytes_before'] / 1024:.1f} KB -> "
        f"{up['db_bytes_after'] / 1024:.1f} KB"
    )
    print(
        f"chat_history.sqlite3: {summary['chat_db_bytes_before'] / 1024:.1f} KB -> "
        f"{summary['chat_db_bytes_after'] / 1024:.1f} KB"
    )
    print(
        f"NTFS compression on data/dataset/records: "
        f"{'enabled' if summary['ntfs_compressed_record_dir'] else 'skipped'}"
    )
else:
    sys.modules[__name__] = _mod
