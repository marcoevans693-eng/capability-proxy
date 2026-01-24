"""
Provider contract layer for Bridge Capability Proxy.

This module defines canonical request/response shapes and the
strict execution contract that all inference providers MUST obey.

Design goals:
- Deterministic
- Single-shot execution (no retries)
- No background or async behavior
- Canonicalized, hashable inputs/outputs
- No provider SDKs or network logic here
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional, Protocol


# -----------------------------
# Canonical Provider Identifiers
# -----------------------------

ProviderName = Literal["openai", "anthropic"]


# -----------------------------
# Canonical Request Envelope
# -----------------------------

@dataclass(frozen=True)
class ProviderRequest:
    """
    Canonical, provider-agnostic request AFTER:
    - proposal
    - preflight
    - policy validation
    - explicit approval

    This object is what gets canonicalized + hashed
    BEFORE any network call is allowed.
    """

    provider: ProviderName
    model: str

    # Canonical message format (already normalized upstream)
    messages: list[dict]

    # Hard cap enforced by policy binder
    output_token_cap: int

    # Optional, policy-bounded parameters
    temperature: Optional[float] = None
    stop: Optional[list[str]] = None


# -----------------------------
# Canonical Response Envelope
# -----------------------------

@dataclass(frozen=True)
class ProviderResponse:
    """
    Canonical provider response AFTER a single network attempt.

    This is what gets canonicalized + hashed
    and written to the immutable ledger.
    """

    provider: ProviderName
    model: str

    # Raw provider payload (exactly one response)
    raw_response: Dict[str, Any]

    # Provider-reported usage, if available
    usage: Optional[Dict[str, Any]] = None

    # HTTP-level metadata captured by executor
    http_status: int = 0
    latency_ms: Optional[int] = None


# -----------------------------
# Provider Execution Contract
# -----------------------------

class ProviderExecutor(Protocol):
    """
    Strict execution contract for inference providers.

    Implementations MUST:
    - Perform exactly ONE network call
    - Perform NO retries
    - Perform NO background or async execution
    - Fail closed on any error
    - Return a ProviderResponse or raise immediately
    """

    def execute_once(self, request: ProviderRequest) -> ProviderResponse:
        """
        Execute a single, governed inference request.

        Preconditions (ENFORCED UPSTREAM):
        - request has passed preflight
        - request has explicit approval
        - request has been policy-bound
        - request has been canonicalized + hashed

        Postconditions:
        - exactly one provider call attempted
        - response is returned or exception raised
        """
        ...
