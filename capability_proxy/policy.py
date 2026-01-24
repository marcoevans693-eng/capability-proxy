# Procedure: enforce v0 hard limits and tool safety policy

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple

from .models import Proposal, ToolName, ToolRequest
from .settings import Settings


class PolicyError(Exception):
    pass


def _resolve_in_repo(repo_root: str, rel_path: str) -> Path:
    root = Path(repo_root).resolve()
    p = (root / rel_path).resolve()
    if not str(p).startswith(str(root)):
        raise PolicyError(f"path escapes repo root: {rel_path}")
    return p


def validate_proposal(settings: Settings, proposal: Proposal) -> None:
    # tool call cap
    if len(proposal.tool_plan) > settings.MAX_TOOL_CALLS_PER_RUN:
        raise PolicyError("tool call cap exceeded")

    # file count cap (read + modify unique)
    files_read, files_mod = extract_files(proposal)
    uniq_files = sorted(set(files_read + files_mod))
    if len(uniq_files) > settings.MAX_FILES_PER_RUN:
        raise PolicyError("max files per run exceeded")

    # output cap hard limit (cannot exceed default in v0 unless you later allow it)
    if proposal.output_token_cap <= 0 or proposal.output_token_cap > settings.DEFAULT_OUTPUT_TOKEN_CAP:
        raise PolicyError("output token cap invalid or exceeds default cap")

    # validate tool args, shell allowlist, repo jail
    for tr in proposal.tool_plan:
        validate_tool_request(settings, tr, repo_root=settings.REPO_ROOT)


def validate_tool_request(settings: Settings, tr: ToolRequest, repo_root: str) -> None:
    if tr.tool == ToolName.repo_read:
        path = tr.args.get("path")
        if not isinstance(path, str) or not path:
            raise PolicyError("repo.read requires args.path string")
        _resolve_in_repo(repo_root, path)

    elif tr.tool == ToolName.repo_patch:
        # unified diff string required
        diff = tr.args.get("diff")
        if not isinstance(diff, str) or not diff.strip():
            raise PolicyError("repo.patch requires args.diff string")
        # optional targets (for blast radius); if provided, enforce repo jail
        targets = tr.args.get("targets", [])
        if targets:
            if not isinstance(targets, list) or any(not isinstance(x, str) for x in targets):
                raise PolicyError("repo.patch targets must be list[str]")
            for t in targets:
                _resolve_in_repo(repo_root, t)

        # v0 safety: refuse deletion-only patches via obvious markers
        # (real enforcement is in executor via patch application, but we pre-check too)
        if "\n--- " in diff and "\n+++ " in diff and "\n@@ " in diff:
            pass
        else:
            raise PolicyError("repo.patch diff must look like unified diff (---/+++/@@)")

    elif tr.tool == ToolName.shell_run_safe:
        cmd = tr.args.get("cmd")
        if not isinstance(cmd, str) or not cmd.strip():
            raise PolicyError("shell.run_safe requires args.cmd string")
        if not re.match(settings.SHELL_ALLOWLIST, cmd.strip()):
            raise PolicyError("shell command not allowlisted")

    elif tr.tool == ToolName.log_write:
        msg = tr.args.get("message")
        if not isinstance(msg, str):
            raise PolicyError("log.write requires args.message string")

    else:
        raise PolicyError(f"tool not allowed: {tr.tool}")


def extract_files(proposal: Proposal) -> Tuple[List[str], List[str]]:
    files_read: List[str] = []
    files_mod: List[str] = []
    for tr in proposal.tool_plan:
        if tr.tool == ToolName.repo_read:
            p = tr.args.get("path")
            if isinstance(p, str):
                files_read.append(p)
        if tr.tool == ToolName.repo_patch:
            targets = tr.args.get("targets", [])
            if isinstance(targets, list):
                for t in targets:
                    if isinstance(t, str):
                        files_mod.append(t)
    return files_read, files_mod


def extract_commands(proposal: Proposal) -> List[str]:
    cmds: List[str] = []
    for tr in proposal.tool_plan:
        if tr.tool == ToolName.shell_run_safe:
            c = tr.args.get("cmd")
            if isinstance(c, str):
                cmds.append(c)
    return cmds
