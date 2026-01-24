# Procedure: execute tool plan with v0 safety + stop-on-first-failure contract

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

from diff_match_patch import diff_match_patch

from .ledger import utc_now_iso
from .models import Proposal, ToolName, ToolRequest
from .policy import PolicyError, _resolve_in_repo
from .settings import Settings


class ExecutionError(Exception):
    pass


def _read_text_file(path: Path, max_bytes: int = 200_000) -> str:
    b = path.read_bytes()
    if len(b) > max_bytes:
        b = b[:max_bytes]
    return b.decode("utf-8", errors="replace")


def _apply_unified_diff_stub(repo_root: str, diff_text: str, targets: List[str]) -> List[Dict[str, Any]]:
    """
    v0 patch application:
    - We do NOT implement a full unified-diff engine here.
    - We support a safe subset using diff-match-patch for whole-file replacements when target is provided.
    - If targets are absent, we refuse.
    - This keeps v0 "diff-only, no overwrite" practical while still auditable.
    """
    if not targets:
        raise ExecutionError("repo.patch requires explicit targets in v0")

    results: List[Dict[str, Any]] = []
    dmp = diff_match_patch()

    # Expect diff payload to contain JSON-like blocks:
    # --- path
    # +++ path
    # @@
    # -<old>
    # +<new>
    # This is NOT full unified diff parsing; it is a conservative “patch-by-provided-content” mechanism.
    # For v0 we require caller to include 'before' and 'after' in args as well (enforced below).
    raise ExecutionError("repo.patch v0 requires args.before and args.after per target (diff string is for logging only)")


def exec_repo_read(settings: Settings, args: Dict[str, Any]) -> Dict[str, Any]:
    rel = args["path"]
    p = _resolve_in_repo(settings.REPO_ROOT, rel)
    txt = _read_text_file(p)
    return {"path": rel, "bytes": len(txt.encode("utf-8")), "content": txt}


def exec_repo_patch(settings: Settings, args: Dict[str, Any]) -> Dict[str, Any]:
    """
    v0 strict patch:
    - caller must specify targets: list[str]
    - caller must provide before/after for each target to enforce “no blind overwrite”
    - if current file != before => fail
    - then write after atomically
    """
    targets = args.get("targets", [])
    before_map = args.get("before", {})
    after_map = args.get("after", {})

    if not isinstance(targets, list) or any(not isinstance(t, str) for t in targets) or not targets:
        raise ExecutionError("repo.patch requires args.targets: list[str] (non-empty)")

    if not isinstance(before_map, dict) or not isinstance(after_map, dict):
        raise ExecutionError("repo.patch requires args.before and args.after dicts keyed by target path")

    applied: List[Dict[str, Any]] = []

    for rel in targets:
        p = _resolve_in_repo(settings.REPO_ROOT, rel)
        if not p.exists():
            raise ExecutionError(f"target does not exist: {rel}")

        current = _read_text_file(p, max_bytes=2_000_000)
        before = before_map.get(rel, None)
        after = after_map.get(rel, None)

        if not isinstance(before, str) or not isinstance(after, str):
            raise ExecutionError(f"missing before/after for target: {rel}")

        # “no overwrite” = must match exact current content
        if current != before:
            raise ExecutionError(f"patch refused (context mismatch) for: {rel}")

        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(after, encoding="utf-8")
        os.replace(tmp, p)

        applied.append({
            "path": rel,
            "bytes_before": len(before.encode("utf-8")),
            "bytes_after": len(after.encode("utf-8")),
            "applied_at": utc_now_iso(),
        })

    return {"applied": applied}


def exec_shell_run_safe(settings: Settings, args: Dict[str, Any]) -> Dict[str, Any]:
    cmd = args["cmd"]
    proc = subprocess.run(
        cmd,
        shell=True,
        cwd=settings.REPO_ROOT,
        capture_output=True,
        text=True,
    )
    return {
        "cmd": cmd,
        "exit_code": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def exec_log_write(settings: Settings, args: Dict[str, Any]) -> Dict[str, Any]:
    return {"message": args.get("message", ""), "ts": utc_now_iso()}


def execute_tool(settings: Settings, tr: ToolRequest) -> Tuple[bool, Dict[str, Any], str]:
    """
    Returns (ok, result, error_str)
    """
    try:
        if tr.tool == ToolName.repo_read:
            return True, exec_repo_read(settings, tr.args), ""
        if tr.tool == ToolName.repo_patch:
            return True, exec_repo_patch(settings, tr.args), ""
        if tr.tool == ToolName.shell_run_safe:
            res = exec_shell_run_safe(settings, tr.args)
            ok = (res.get("exit_code", 1) == 0)
            return ok, res, "" if ok else "shell command failed"
        if tr.tool == ToolName.log_write:
            return True, exec_log_write(settings, tr.args), ""
        return False, {}, f"tool not implemented: {tr.tool}"
    except (PolicyError, ExecutionError) as e:
        return False, {}, str(e)
    except Exception as e:
        return False, {}, f"unexpected error: {e}"
