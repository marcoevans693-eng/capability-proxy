# Procedure: read-only ledger accessors (must NOT create directories or write files)

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .models import RunRecord


@dataclass(frozen=True)
class LedgerPathsRO:
    run_dir: Path
    run_json: Path
    events_jsonl: Path
    receipt_json: Path


def _paths_ro(data_root: str, run_id: str) -> LedgerPathsRO:
    root = Path(data_root).resolve()
    run_dir = (root / "runs" / run_id).resolve()
    return LedgerPathsRO(
        run_dir=run_dir,
        run_json=run_dir / "run.json",
        events_jsonl=run_dir / "events.jsonl",
        receipt_json=run_dir / "receipt.json",
    )


def run_exists(data_root: str, run_id: str) -> bool:
    p = _paths_ro(data_root, run_id)
    # A run is considered to exist if the snapshot file exists.
    return p.run_json.exists()


def load_run_snapshot_ro(data_root: str, run_id: str) -> Optional[RunRecord]:
    p = _paths_ro(data_root, run_id)
    if not p.run_json.exists():
        return None
    data = json.loads(p.run_json.read_text("utf-8"))
    return RunRecord.model_validate(data)


def list_runs_page_ro(
    data_root: str,
    *,
    limit: int = 50,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    """
    Read-only, deterministic run index paging.

    Deterministic ordering:
      - directory name ordering (lexicographic by run_id)

    Behavior:
      - lists directories only under <data_root>/runs
      - for each directory, attempts to load run.json via RunRecord parsing
      - skips runs with missing/invalid run.json (no hard failure)
      - applies offset/limit AFTER deterministic ordering (by directory name)

    MUST NOT create directories or write files.
    """
    if limit <= 0:
        raise ValueError("limit must be >= 1")
    if offset < 0:
        raise ValueError("offset must be >= 0")

    root = Path(data_root).resolve()
    runs_dir = (root / "runs").resolve()
    if not runs_dir.exists() or not runs_dir.is_dir():
        return []

    run_ids: List[str] = []
    for p in runs_dir.iterdir():
        if p.is_dir():
            run_ids.append(p.name)

    run_ids.sort()  # deterministic by directory name
    page_ids = run_ids[offset : offset + limit]

    out: List[Dict[str, Any]] = []
    for run_id in page_ids:
        try:
            run = load_run_snapshot_ro(data_root, run_id)
            if not run:
                continue
            out.append(
                {
                    "run_id": run.run_id,
                    "state": str(run.state),
                    "created_at": run.created_at,
                    "created_by": run.created_by,
                }
            )
        except Exception:
            # Skip invalid/unparseable run.json; do NOT 500.
            continue

    return out


def read_events_page_ro(
    data_root: str,
    run_id: str,
    *,
    limit: int = 200,
    offset: int = 0,
) -> Optional[List[Dict[str, Any]]]:
    """
    Read-only, deterministic events paging.

    - Streams events.jsonl without loading the full file.
    - Skips `offset` events, then returns up to `limit` events.
    - MUST NOT create directories or write files.
    """
    if limit <= 0:
        raise ValueError("limit must be >= 1")
    if offset < 0:
        raise ValueError("offset must be >= 0")

    p = _paths_ro(data_root, run_id)
    if not p.events_jsonl.exists():
        return None

    events: List[Dict[str, Any]] = []
    with open(p.events_jsonl, "rb") as f:
        for idx, raw in enumerate(f):
            if idx < offset:
                continue

            line = raw.decode("utf-8").strip()
            if not line:
                continue

            events.append(json.loads(line))
            if len(events) >= limit:
                break

    return events


def read_events_ro(data_root: str, run_id: str) -> Optional[List[Dict[str, Any]]]:
    """
    Back-compat helper (may load many events).
    Prefer read_events_page_ro().
    """
    return read_events_page_ro(data_root, run_id, limit=10_000_000, offset=0)


def read_receipt_ro(data_root: str, run_id: str) -> Optional[Dict[str, Any]]:
    p = _paths_ro(data_root, run_id)
    if not p.receipt_json.exists():
        return None
    return json.loads(p.receipt_json.read_text("utf-8"))
