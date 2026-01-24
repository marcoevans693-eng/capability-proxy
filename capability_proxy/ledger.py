# Procedure: append-only ledger for runs/events/receipts (immutable-by-convention)

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from .models import RunRecord


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_json(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(blob)


@dataclass(frozen=True)
class LedgerPaths:
    run_dir: Path
    run_json: Path
    events_jsonl: Path
    receipt_json: Path


class Ledger:
    """
    File-based, append-only-by-convention ledger.
    - events.jsonl is strictly append-only
    - run.json is rewritten as a snapshot (still fully reconstructable from events)
    - receipt.json written once at terminal state
    """

    def __init__(self, data_root: str):
        self.data_root = Path(data_root).resolve()
        self.data_root.mkdir(parents=True, exist_ok=True)

    def _paths(self, run_id: str) -> LedgerPaths:
        run_dir = (self.data_root / "runs" / run_id).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        return LedgerPaths(
            run_dir=run_dir,
            run_json=run_dir / "run.json",
            events_jsonl=run_dir / "events.jsonl",
            receipt_json=run_dir / "receipt.json",
        )

    def append_event(self, run_id: str, event_type: str, payload: Dict[str, Any]) -> None:
        p = self._paths(run_id)
        event = {
            "ts": utc_now_iso(),
            "type": event_type,
            "payload": payload,
        }
        line = (json.dumps(event, separators=(",", ":")) + "\n").encode("utf-8")
        # append-only
        with open(p.events_jsonl, "ab") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    def save_run_snapshot(self, run: RunRecord) -> None:
        p = self._paths(run.run_id)
        blob = run.model_dump_json(indent=2).encode("utf-8")
        tmp = p.run_json.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p.run_json)

    def load_run_snapshot(self, run_id: str) -> Optional[RunRecord]:
        p = self._paths(run_id)
        if not p.run_json.exists():
            return None
        data = json.loads(p.run_json.read_text("utf-8"))
        return RunRecord.model_validate(data)

    def write_receipt_once(self, run_id: str, receipt_obj: Dict[str, Any]) -> str:
        p = self._paths(run_id)
        if p.receipt_json.exists():
            # never overwrite receipts
            return sha256_json(json.loads(p.receipt_json.read_text("utf-8")))
        blob = json.dumps(receipt_obj, indent=2, sort_keys=True).encode("utf-8")
        with open(p.receipt_json, "xb") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        return sha256_bytes(blob)

    def receipt_exists(self, run_id: str) -> bool:
        return self._paths(run_id).receipt_json.exists()
