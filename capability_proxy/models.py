# Procedure: define run/proposal/preflight/receipt schemas used by the state machine

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ProviderModel(BaseModel):
    provider: str = Field(..., examples=["openai", "anthropic"])
    model: str = Field(..., examples=["gpt-4o-mini", "claude-3-5-sonnet"])


class ToolName(str, Enum):
    repo_read = "repo.read"
    repo_patch = "repo.patch"
    shell_run_safe = "shell.run_safe"
    log_write = "log.write"


class ToolRequest(BaseModel):
    tool: ToolName
    sequence_no: int
    args: Dict[str, Any] = Field(default_factory=dict)


class Proposal(BaseModel):
    provider_model: ProviderModel
    output_token_cap: int = 1200
    tool_plan: List[ToolRequest] = Field(default_factory=list)
    messages: Optional[List[Dict[str, Any]]] = None


class RunState(str, Enum):
    DRAFT = "DRAFT"
    PREFLIGHTED = "PREFLIGHTED"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    APPROVED = "APPROVED"
    EXECUTING = "EXECUTING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class PreflightTokenEstimates(BaseModel):
    input_tokens_min: int
    input_tokens_likely: int
    input_tokens_max: int
    output_token_cap: int
    worst_case_total_tokens: int


class PreflightCostEstimates(BaseModel):
    worst_case_cost_usd: Optional[float]
    per_run_cap_usd: float
    daily_cap_usd: float
    spent_today_usd: float
    remaining_today_usd: float
    verdict: str  # OK or REJECT
    reason: Optional[str] = None


class PreflightBlastRadius(BaseModel):
    files_to_read: List[str] = Field(default_factory=list)
    files_to_modify: List[str] = Field(default_factory=list)
    commands_to_execute: List[str] = Field(default_factory=list)
    external_calls: List[str] = Field(default_factory=list)  # providers only
    tool_calls_count: int = 0


class PreflightReport(BaseModel):
    run_id: str
    provider_model: ProviderModel
    token_estimates: PreflightTokenEstimates
    cost_estimates: PreflightCostEstimates
    blast_radius: PreflightBlastRadius
    execution_plan_high_level: str
    stop_conditions: List[str]
    explicit_approval_required: str = "APPROVE EXECUTE"


class Approval(BaseModel):
    approved_at: str
    phrase: str
    preflight_hash: str


class RunRecord(BaseModel):
    run_id: str
    created_at: str
    created_by: str
    state: RunState = RunState.DRAFT
    proposal: Proposal
    preflight: Optional[PreflightReport] = None
    preflight_hash: Optional[str] = None
    approval: Optional[Approval] = None
    execution_started_at: Optional[str] = None
    execution_finished_at: Optional[str] = None
    last_error: Optional[str] = None


class CreateRunRequest(BaseModel):
    created_by: str
    proposal: Proposal


class CreateRunResponse(BaseModel):
    run_id: str
    state: RunState


class ApproveRequest(BaseModel):
    phrase: str


class ExecuteResponse(BaseModel):
    run_id: str
    state: RunState
