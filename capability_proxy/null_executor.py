# capability_proxy/null_executor.py
"""
Null provider executor.

This executor is intentionally inert.
It exists to prove the governed execution path without
allowing any network or provider interaction.
"""

from __future__ import annotations

from capability_proxy.providers import ProviderExecutor, ProviderRequest, ProviderResponse


class NullProviderExecutor(ProviderExecutor):
    """
    A provider executor that never executes.

    Used for:
    - wiring validation
    - call graph proof
    - safety enforcement during early stages
    """

    def execute_once(self, request: ProviderRequest) -> ProviderResponse:
        raise RuntimeError(
            "NullProviderExecutor invoked: no provider execution is allowed in this mode."
        )
