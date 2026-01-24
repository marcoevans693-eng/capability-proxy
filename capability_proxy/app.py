# Procedure: FastAPI app wiring run lifecycle (create -> preflight -> approve -> execute -> receipt)

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .executor import execute_tool
from .ledger import Ledger, sha256_json, utc_now_iso
from .models import (
    ApproveRequest,
    CreateRunRequest,
    CreateRunResponse,
    ExecuteResponse,
    RunRecord,
    RunState,
    ToolRequest,
)
from .policy import PolicyError, validate_proposal
from .preflight import build_preflight_report
from .settings import get_settings


app = FastAPI(title="Bridge Capability Proxy v0")
settings = get_settings()
ledger = Ledger(settings.DATA_ROOT)


def _load_or_404(run_id: str) -> RunRecord:
    run = ledger.load_run_snapshot(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="run not found")
    return run


def _spent_today_stub() -> float:
    # v0: no cross-run aggregation yet; treat as 0 until we implement daily ledger.
    # This keeps the contract explicit: costs are conservative + enforced by caps once pricing table is real.
    return 0.0


@app.post("/runs", response_model=CreateRunResponse)
def create_run(req: CreateRunRequest) -> CreateRunResponse:
    # validate proposal against hard caps + allowlists
    try:
        validate_proposal(settings, req.proposal)
    except PolicyError as e:
        raise HTTPException(status_code=400, detail=f"policy violation: {e}")

    run_id = __import__("uuid").uuid4().hex
    run = RunRecord(
        run_id=run_id,
        created_at=utc_now_iso(),
        created_by=req.created_by,
        state=RunState.DRAFT,
        proposal=req.proposal,
    )

    ledger.append_event(run_id, "run.created", {"created_by": req.created_by})
    ledger.save_run_snapshot(run)
    return CreateRunResponse(run_id=run_id, state=run.state)


@app.post("/runs/{run_id}/preflight")
def preflight(run_id: str) -> Dict[str, Any]:
    run = _load_or_404(run_id)
    if run.state not in (RunState.DRAFT, RunState.PREFLIGHTED, RunState.AWAITING_APPROVAL):
        raise HTTPException(status_code=400, detail="run not in preflightable state")

    # validate again (proposal could have been edited out-of-band)
    try:
        validate_proposal(settings, run.proposal)
    except PolicyError as e:
        raise HTTPException(status_code=400, detail=f"policy violation: {e}")

    spent_today = _spent_today_stub()
    report, preflight_hash = build_preflight_report(settings, run.run_id, run.proposal, spent_today)

    # enforce REJECT by refusing to advance to approval
    if report.cost_estimates.verdict != "OK":
        ledger.append_event(run_id, "run.preflight_rejected", report.model_dump())
        run.preflight = report
        run.preflight_hash = preflight_hash
        run.state = RunState.PREFLIGHTED
        ledger.save_run_snapshot(run)
        return {"run_id": run_id, "preflight": report.model_dump(), "preflight_hash": preflight_hash}

    ledger.append_event(run_id, "run.preflight_ok", report.model_dump())
    run.preflight = report
    run.preflight_hash = preflight_hash
    run.state = RunState.AWAITING_APPROVAL
    ledger.save_run_snapshot(run)
    return {"run_id": run_id, "preflight": report.model_dump(), "preflight_hash": preflight_hash}


@app.post("/runs/{run_id}/approve")
def approve(run_id: str, req: ApproveRequest) -> Dict[str, Any]:
    run = _load_or_404(run_id)

    if run.state != RunState.AWAITING_APPROVAL:
        raise HTTPException(status_code=400, detail="run not awaiting approval")

    if not run.preflight or not run.preflight_hash:
        raise HTTPException(status_code=400, detail="missing preflight")

    if req.phrase != "APPROVE EXECUTE":
        ledger.append_event(run_id, "run.approval_failed", {"phrase": req.phrase})
        raise HTTPException(status_code=403, detail="exact approval phrase required")

    approval_obj = {
        "approved_at": utc_now_iso(),
        "phrase": req.phrase,
        "preflight_hash": run.preflight_hash,
    }

    ledger.append_event(run_id, "run.approved", approval_obj)
    run.approval = __import__("capability_proxy.models", fromlist=["Approval"]).Approval(**approval_obj)
    run.state = RunState.APPROVED
    ledger.save_run_snapshot(run)
    return {"run_id": run_id, "state": run.state, "approval": approval_obj}


@app.post("/runs/{run_id}/execute", response_model=ExecuteResponse)
def execute(run_id: str) -> ExecuteResponse:
    run = _load_or_404(run_id)

    if run.state != RunState.APPROVED:
        raise HTTPException(status_code=400, detail="run not approved")

    if not run.preflight or not run.preflight_hash or not run.approval:
        raise HTTPException(status_code=400, detail="missing preflight/approval")

    # bind approval to preflight hash (tamper guard)
    if run.approval.preflight_hash != run.preflight_hash:
        raise HTTPException(status_code=403, detail="approval no longer valid for this preflight")

    # mark executing
    run.state = RunState.EXECUTING
    run.execution_started_at = utc_now_iso()
    ledger.append_event(run_id, "run.executing", {"started_at": run.execution_started_at})
    ledger.save_run_snapshot(run)

    tool_results: List[Dict[str, Any]] = []
    ok_all = True
    last_error = None

    for tr in run.proposal.tool_plan:
        ok, res, err = execute_tool(settings, tr)
        event_payload = {
            "sequence_no": tr.sequence_no,
            "tool": tr.tool.value,
            "args": tr.args,
            "ok": ok,
            "result": res,
            "error": err,
        }
        ledger.append_event(run_id, "tool.invoked", event_payload)
        tool_results.append(event_payload)

        if not ok:
            ok_all = False
            last_error = err or "tool failed"
            if settings.STOP_ON_FIRST_FAILURE:
                break

    run.execution_finished_at = utc_now_iso()
    run.last_error = last_error

    if ok_all:
        run.state = RunState.SUCCEEDED
        ledger.append_event(run_id, "run.succeeded", {"finished_at": run.execution_finished_at})
    else:
        run.state = RunState.FAILED
        ledger.append_event(run_id, "run.failed", {"finished_at": run.execution_finished_at, "error": last_error})

    ledger.save_run_snapshot(run)

    # immutable receipt
    receipt_obj = {
        "run_id": run_id,
        "created_at": run.created_at,
        "created_by": run.created_by,
        "state": run.state,
        "preflight_hash": run.preflight_hash,
        "approval": run.approval.model_dump() if run.approval else None,
        "execution_started_at": run.execution_started_at,
        "execution_finished_at": run.execution_finished_at,
        "tool_results": tool_results,
        "failure_contract": {
            "auto_retries": False,
            "auto_rollback": False,
            "repo_state_unchanged_by_proxy": True,
        },
        "ts": utc_now_iso(),
    }
    receipt_hash = ledger.write_receipt_once(run_id, receipt_obj)
    ledger.append_event(run_id, "run.receipt_written", {"receipt_hash": receipt_hash})

    return ExecuteResponse(run_id=run_id, state=run.state)


# Minimal OpenAI-compatible stub so Continue can point at this proxy during bring-up
class ChatCompletionsReq(BaseModel):
    model: str
    messages: List[Dict[str, Any]]
    max_tokens: int | None = None


@app.post("/v1/chat/completions")
def chat_completions_stub(req: ChatCompletionsReq) -> Dict[str, Any]:
    # This is intentionally non-functional until provider pass-through is approved/implemented.
    content = (
        "Capability Proxy v0 is running. Provider pass-through is disabled. "
        "Use /runs preflight+approval+execute APIs for governed tool runs."
    )
    return {
        "id": "stub",
        "object": "chat.completion",
        "created": int(datetime.now(timezone.utc).timestamp()),
        "model": req.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
