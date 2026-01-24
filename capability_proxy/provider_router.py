# capability_proxy/provider_router.py
"""
Provider routing and policy binding layer (Option A).

This module performs:
- Provider selection
- Policy enforcement (caps, invariants)
- Canonicalization
- Hashing

NO network calls are allowed here.
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from typing import Any, Dict

from capability_proxy.providers import ProviderName, ProviderRequest


# -----------------------------
# Canonicalized Provider Payload
# -----------------------------

@dataclass(frozen=True)
class CanonicalProviderPayload:
    """
    Canonical, policy-bound provider payload ready for execution.

    This object MUST be fully deterministic and hashable.
    """

    provider: ProviderName
    model: str
    payload: Dict[str, Any]
    canonical_json: str
    sha256: str


# -----------------------------
# Policy / Invariant Enforcement
# -----------------------------

def _enforce_invariants(request: ProviderRequest) -> None:
    """
    Enforce Option A hard invariants.

    Fail closed on any violation.
    """

    if request.output_token_cap <= 0:
        raise ValueError("output_token_cap must be > 0")

    # Explicitly forbid unsupported behaviors in v0
    # (future versions may relax these)
    forbidden_fields = {
        "stream",
        "n",
        "best_of",
        "parallel_tool_calls",
        "background",
        "retry",
    }

    for key in request.__dict__.keys():
        if key in forbidden_fields:
            raise ValueError(f"Forbidden request field detected: {key}")


# -----------------------------
# Canonicalization + Hashing
# -----------------------------

def _canonicalize_payload(payload: Dict[str, Any]) -> str:
    """
    Produce a deterministic JSON string suitable for hashing.
    """
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _hash_canonical(canonical_json: str) -> str:
    """
    Compute SHA-256 hash of canonical JSON.
    """
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


# -----------------------------
# Provider Routing Entry Point
# -----------------------------

def bind_and_canonicalize(request: ProviderRequest) -> CanonicalProviderPayload:
    """
    Bind a ProviderRequest to a canonical, policy-enforced provider payload.

    Preconditions (ENFORCED UPSTREAM):
    - request is approved
    - request passed preflight
    - pricing + caps validated

    Postconditions:
    - deterministic payload
    - stable hash
    - NO side effects
    """

    _enforce_invariants(request)

    # Provider-specific minimal payloads
    if request.provider == "openai":
        payload = {
            "model": request.model,
            "messages": request.messages,
            "max_tokens": request.output_token_cap,
        }

        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.stop is not None:
            payload["stop"] = request.stop

    elif request.provider == "anthropic":
        payload = {
            "model": request.model,
            "messages": request.messages,
            "max_tokens": request.output_token_cap,
        }

        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.stop is not None:
            payload["stop_sequences"] = request.stop

    else:
        raise ValueError(f"Unknown provider: {request.provider}")

    canonical_json = _canonicalize_payload(payload)
    sha256 = _hash_canonical(canonical_json)

    return CanonicalProviderPayload(
        provider=request.provider,
        model=request.model,
        payload=payload,
        canonical_json=canonical_json,
        sha256=sha256,
    )
