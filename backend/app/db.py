"""Backend import path for the shared MongoDB storage layer."""
import sys
from pathlib import Path

# The documented backend launcher runs from backend/.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rag.db import (  # noqa: E402
    DB_NAME as DB_NAME,
    MONGO_URI as MONGO_URI,
    emb_to_bin as emb_to_bin,
    ensure_indexes as ensure_indexes,
    get_db as get_db,
    key_of as key_of,
    load_array as load_array,
    load_blob as load_blob,
    load_meta as load_meta,
    papers_count as papers_count,
    save_array as save_array,
    save_blob as save_blob,
    update_papers as update_papers,
    upsert_papers as upsert_papers,
)
