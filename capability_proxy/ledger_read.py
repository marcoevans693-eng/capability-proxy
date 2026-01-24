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


def read_events_ro(data_root: str, run_id: str) -> Optional[List[Dict[str, Any]]]:
    p = _paths_ro(data_root, run_id)
    if not p.events_jsonl.exists():
        return None

    events: List[Dict[str, Any]] = []
    with open(p.events_jsonl, "rb") as f:
        for raw in f:
            line = raw.decode("utf-8").strip()
            if not line:
                continue
            events.append(json.loads(line))
    return events


def read_receipt_ro(data_root: str, run_id: str) -> Optional[Dict[str, Any]]:
    p = _paths_ro(data_root, run_id)
    if not p.receipt_json.exists():
        return None
    return json.loads(p.receipt_json.read_text("utf-8"))
