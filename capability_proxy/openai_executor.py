# Procedure: OpenAIProviderExecutor (single-shot HTTP call; fail-closed; no SDK)

from __future__ import annotations

import os
import time
from typing import Any, Dict

import httpx

from capability_proxy.provider_router import bind_and_canonicalize
from capability_proxy.providers import ProviderExecutor, ProviderRequest, ProviderResponse


class OpenAIProviderExecutor(ProviderExecutor):
    """
    Minimal OpenAI executor for Bridge Capability Proxy v0.

    Contract:
    - exactly ONE HTTP request
    - no retries
    - no streaming
    - fail closed (raise on any error)
    """

    def __init__(self, timeout_s: float = 30.0) -> None:
        self._timeout_s = timeout_s

    def execute_once(self, request: ProviderRequest) -> ProviderResponse:
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise ValueError("OPENAI_API_KEY missing")

        if request.provider != "openai":
            raise ValueError(f"OpenAIProviderExecutor cannot handle provider={request.provider}")

        canonical = bind_and_canonicalize(request)

        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        t0 = time.perf_counter()
        with httpx.Client(timeout=self._timeout_s) as client:
            r = client.post(url, headers=headers, json=canonical.payload)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        http_status = int(r.status_code)

        # Fail closed on any non-2xx response
        if http_status < 200 or http_status >= 300:
            body_snip = r.text[:800]
            raise RuntimeError(f"OpenAI HTTP {http_status}: {body_snip}")

        data: Dict[str, Any] = r.json()

        usage = data.get("usage")
        if usage is not None and not isinstance(usage, dict):
            usage = None

        return ProviderResponse(
            provider="openai",
            model=request.model,
            raw_response=data,
            usage=usage,
            http_status=http_status,
            latency_ms=latency_ms,
        )
