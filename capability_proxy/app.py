# Procedure: FastAPI app wiring run lifecycle (create -> preflight -> approve -> execute -> receipt)

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException, Query
from .executor import execute_tool
from .ledger import Ledger, utc_now_iso
from .ledger_read import (
    load_run_snapshot_ro,
    read_events_page_ro,
    read_receipt_ro,
    list_runs_page_ro,
)
from .models import (
    ApproveRequest,
    CreateRunRequest,
    CreateRunResponse,
    ExecuteResponse,
    RunRecord,
    RunState,
)
from .null_executor import NullProviderExecutor
from .openai_executor import OpenAIProviderExecutor
from .policy import PolicyError, validate_proposal
from .preflight import build_preflight_report
from .provider_router import bind_and_canonicalize
from .providers import ProviderRequest
from .settings import get_settings


app = FastAPI(title="Bridge Capability Proxy v0")
settings = get_settings()
ledger = Ledger(settings.DATA_ROOT)


def _load_or_404_readonly(run_id: str) -> RunRecord:
    """
    Read-only load for operability endpoints.

    MUST NOT create directories or write files.
    """
    run = load_run_snapshot_ro(settings.DATA_ROOT, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="run not found")
    return run


def _spent_today_stub() -> float:
    # v0: no cross-run aggregation yet; treat as 0 until we implement daily ledger.
    return 0.0


# -----------------------------
# Read-only operability endpoints
# -----------------------------

@app.get("/runs")
def list_runs(
    limit: int = Query(50, ge=1, le=5000),
    offset: int = Query(0, ge=0),
    raw: bool = Query(False),
) -> Any:
    runs = list_runs_page_ro(settings.DATA_ROOT, limit=limit, offset=offset)
    if raw:
        return runs
    returned = len(runs)
    next_offset = offset + returned
    return {
        "paging": {
            "limit": limit,
            "offset": offset,
            "returned": returned,
            "next_offset": next_offset,
        },
        "runs": runs,
    }


@app.get("/runs/{run_id}", response_model=RunRecord)
def get_run(run_id: str) -> RunRecord:
    return _load_or_404_readonly(run_id)


@app.get("/runs/{run_id}/events")
def get_run_events(
    run_id: str,
    limit: int = Query(200, ge=1, le=5000),
    offset: int = Query(0, ge=0),
    raw: bool = Query(False),
) -> Any:
    _ = _load_or_404_readonly(run_id)  # ensures 404 without side effects
    events = read_events_page_ro(settings.DATA_ROOT, run_id, limit=limit, offset=offset)
    if events is None:
        raise HTTPException(status_code=404, detail="events not found")
    if raw:
        return events
    next_offset = offset + len(events)
    return {
        "run_id": run_id,
        "paging": {
            "limit": limit,
            "offset": offset,
            "returned": len(events),
            "next_offset": next_offset,
        },
        "events": events,
    }


@app.get("/runs/{run_id}/receipt")
def get_run_receipt(
    run_id: str,
    raw: bool = Query(False),
) -> Any:
    _ = _load_or_404_readonly(run_id)  # ensures 404 without side effects
    receipt = read_receipt_ro(settings.DATA_ROOT, run_id)
    if receipt is None:
        raise HTTPException(status_code=404, detail="receipt not found")
    if raw:
        return receipt
    return {"run_id": run_id, "receipt": receipt}


# -----------------------------
# Write path (governed lifecycle)
# -----------------------------

def _load_or_404(run_id: str) -> RunRecord:
    # NOTE: this path is allowed to create the run directory because it is the governed write path.
    run = ledger.load_run_snapshot(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="run not found")
    return run


@app.post("/runs", response_model=CreateRunResponse)
def create_run(req: CreateRunRequest) -> CreateRunResponse:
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

    try:
        validate_proposal(settings, run.proposal)
    except PolicyError as e:
        raise HTTPException(status_code=400, detail=f"policy violation: {e}")

    spent_today = _spent_today_stub()
    report, preflight_hash = build_preflight_report(settings, run.run_id, run.proposal, spent_today)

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


def _select_provider_executor(provider: str):
    # v0: openai only; everything else remains fail-closed
    if provider == "openai":
        return OpenAIProviderExecutor()
    return NullProviderExecutor()


def _execute_provider_attempt(run: RunRecord) -> Dict[str, Any]:
    if not run.proposal.messages:
        raise HTTPException(status_code=400, detail="missing proposal.messages for provider execution")

    provider_req = ProviderRequest(
        provider=run.proposal.provider_model.provider,  # type: ignore[arg-type]
        model=run.proposal.provider_model.model,
        messages=run.proposal.messages,
        output_token_cap=run.proposal.output_token_cap,
        temperature=None,
        stop=None,
    )

    canonical = bind_and_canonicalize(provider_req)

    envelope = {
        "provider": canonical.provider,
        "model": canonical.model,
        "payload_sha256": canonical.sha256,
        "canonical_json": canonical.canonical_json,
    }

    ledger.append_event(run.run_id, "provider.bound", envelope)

    executor = _select_provider_executor(provider_req.provider)

    try:
        resp = executor.execute_once(provider_req)

        ok_payload = {
            "ok": True,
            "http_status": resp.http_status,
            "latency_ms": resp.latency_ms,
            "usage": resp.usage,
            **envelope,
        }
        ledger.append_event(run.run_id, "provider.attempt_succeeded", ok_payload)

        # Include raw_response for receipt auditability
        return {**ok_payload, "raw_response": resp.raw_response}

    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        ledger.append_event(run.run_id, "provider.attempt_failed_closed", {"error": err, **envelope})
        return {"ok": False, "error": err, **envelope}


@app.post("/runs/{run_id}/execute", response_model=ExecuteResponse)
def execute(run_id: str) -> ExecuteResponse:
    run = _load_or_404(run_id)

    if run.state != RunState.APPROVED:
        raise HTTPException(status_code=400, detail="run not approved")

    if not run.preflight or not run.preflight_hash or not run.approval:
        raise HTTPException(status_code=400, detail="missing preflight/approval")

    if run.approval.preflight_hash != run.preflight_hash:
        raise HTTPException(status_code=403, detail="approval no longer valid for this preflight")

    run.state = RunState.EXECUTING
    run.execution_started_at = utc_now_iso()
    ledger.append_event(run_id, "run.executing", {"started_at": run.execution_started_at})
    ledger.save_run_snapshot(run)

    tool_results: List[Dict[str, Any]] = []
    provider_attempt: Dict[str, Any] | None = None
    ok_all = True
    last_error = None

    if run.proposal.messages is not None:
        provider_attempt = _execute_provider_attempt(run)
        ok_all = bool(provider_attempt.get("ok"))
        if not ok_all:
            last_error = provider_attempt.get("error") or "provider attempt failed closed"
    else:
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
        ledger.append_event(
            run_id,
            "run.failed",
            {"finished_at": run.execution_finished_at, "error": last_error},
        )

    ledger.save_run_snapshot(run)

    receipt_obj = {
        "run_id": run_id,
        "created_at": run.created_at,
        "created_by": run.created_by,
        "state": run.state,
        "preflight_hash": run.preflight_hash,
        "approval": run.approval.model_dump() if run.approval else None,
        "execution_started_at": run.execution_started_at,
        "execution_finished_at": run.execution_finished_at,
        "provider_attempt": provider_attempt,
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
