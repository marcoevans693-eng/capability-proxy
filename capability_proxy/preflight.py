# Procedure: build mandatory preflight report (God-mode gate)

from __future__ import annotations

import json
from typing import Any, Dict, Tuple

from .ledger import sha256_json, utc_now_iso
from .models import (
    PreflightBlastRadius,
    PreflightCostEstimates,
    PreflightReport,
    PreflightTokenEstimates,
    Proposal,
)
from .policy import extract_commands, extract_files
from .settings import Settings
from .token_estimation import estimate_tokens, estimate_cost_usd


def _safe_int(x: int) -> int:
    return int(x) if x >= 0 else 0


def estimate_tokens_stub(proposal: Proposal) -> Tuple[int, int, int]:
    """
    v0 token estimator (conservative stub):
    - This does NOT call providers.
    - It approximates tokens from tool plan size + fixed overhead.
    Replace with tokenizer-based estimates later.
    """
    # fixed overhead for system/tool schemas/guardrails (conservative)
    overhead = 900

    # each tool request adds some prompt/JSON overhead
    per_tool = 220 * len(proposal.tool_plan)

    # provider/model name overhead
    pm = 40

    likely = overhead + per_tool + pm
    min_t = int(likely * 0.85)
    max_t = int(likely * 1.25)

    return _safe_int(min_t), _safe_int(likely), _safe_int(max_t)


def _pricing_table(settings: Settings) -> Dict[str, Any]:
    try:
        return json.loads(settings.PROVIDER_PRICING_JSON or "{}")
    except Exception:
        return {}


def estimate_worst_case_cost_usd(
    settings: Settings,
    provider: str,
    model: str,
    input_tokens_max: int,
    output_cap: int,
) -> Tuple[float | None, str]:
    """
    Returns (cost, note). If pricing missing => cost=inf and note indicates reject.
    Pricing format:
    {
      "openai": { "gpt-4o-mini": {"in_per_1m": 0.15, "out_per_1m": 0.60}, ... },
      "anthropic": { "claude-3-5-sonnet": {"in_per_1m": X, "out_per_1m": Y}, ... }
    }
    """
    table = _pricing_table(settings)
    prov = table.get(provider, {})
    pm = prov.get(model, None)
    if not pm:
        return None, "pricing_missing"

    in_rate = float(pm.get("in_per_1m", 0.0))
    out_rate = float(pm.get("out_per_1m", 0.0))

    cost = (input_tokens_max / 1_000_000.0) * in_rate + (output_cap / 1_000_000.0) * out_rate
    return float(cost), "ok"


def build_preflight_report(
    settings: Settings,
    run_id: str,
    proposal: Proposal,
    spent_today_usd: float,
) -> Tuple[PreflightReport, str]:
    # blast radius extraction
    files_read, files_mod = extract_files(proposal)
    cmds = extract_commands(proposal)

    blast = PreflightBlastRadius(
        files_to_read=files_read,
        files_to_modify=files_mod,
        commands_to_execute=cmds,
        external_calls=[proposal.provider_model.provider],
        tool_calls_count=len(proposal.tool_plan),
    )

    # token estimates
    if proposal.messages:
        est = estimate_tokens(
            provider=proposal.provider_model.provider,
            model=proposal.provider_model.model,
            messages=proposal.messages,
            completion_tokens_cap=proposal.output_token_cap,
        )
        t_min = int(est.prompt_tokens * 0.85)
        t_likely = int(est.prompt_tokens)
        t_max = int(est.prompt_tokens * 1.25)
    else:
        t_min, t_likely, t_max = estimate_tokens_stub(proposal)

    tokens = PreflightTokenEstimates(
        input_tokens_min=_safe_int(t_min),
        input_tokens_likely=_safe_int(t_likely),
        input_tokens_max=_safe_int(t_max),
        output_token_cap=proposal.output_token_cap,
        worst_case_total_tokens=_safe_int(t_max) + proposal.output_token_cap,
    )

    # cost estimate
    worst_cost, note = estimate_worst_case_cost_usd(
        settings,
        proposal.provider_model.provider,
        proposal.provider_model.model,
        input_tokens_max=t_max,
        output_cap=proposal.output_token_cap,
    )

    remaining_today = max(0.0, settings.DAILY_COST_CAP_USD - float(spent_today_usd))
    verdict = "OK"
    reason = None

    if note == "pricing_missing":
        # cost unknown; do not reject solely on missing pricing
        worst_cost = None

    if worst_cost is not None and worst_cost > settings.PER_RUN_COST_CAP_USD:
        verdict = "REJECT"
        reason = "per-run cost cap would be exceeded"

    if worst_cost is not None and float(spent_today_usd) + worst_cost > settings.DAILY_COST_CAP_USD:
        verdict = "REJECT"
        reason = "daily cost cap would be exceeded"

    cost = PreflightCostEstimates(
        worst_case_cost_usd=(None if worst_cost is None else float(worst_cost)),
        per_run_cap_usd=settings.PER_RUN_COST_CAP_USD,
        daily_cap_usd=settings.DAILY_COST_CAP_USD,
        spent_today_usd=float(spent_today_usd),
        remaining_today_usd=float(remaining_today),
        verdict=verdict,
        reason=reason,
    )

    report = PreflightReport(
        run_id=run_id,
        provider_model=proposal.provider_model,
        token_estimates=tokens,
        cost_estimates=cost,
        blast_radius=blast,
        execution_plan_high_level="Validate proposal -> await approval -> execute tool plan in order with stop-on-first-failure.",
        stop_conditions=[
            "Stop if any policy violation is detected.",
            "Stop on first failing shell command (non-zero exit).",
            "Stop if tool call cap would be exceeded.",
            "Stop if repo path escapes REPO_ROOT.",
        ],
        explicit_approval_required="APPROVE EXECUTE",
    )

    preflight_hash = sha256_json(report.model_dump())
    return report, preflight_hash
