# Procedure: define all hard limits and environment wiring for Capability Proxy v0

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CAP_", case_sensitive=False)

    # Filesystem boundaries
    REPO_ROOT: str = "/workspaces"              # jail root for repo.read/repo.patch
    DATA_ROOT: str = "./cap_proxy_data"         # immutable receipts/events live here

    # Hard limits (initial defaults)
    PER_RUN_COST_CAP_USD: float = 1.50
    DAILY_COST_CAP_USD: float = 5.00
    DEFAULT_OUTPUT_TOKEN_CAP: int = 1200

    MAX_FILES_PER_RUN: int = 10
    MAX_TOOL_CALLS_PER_RUN: int = 8

    STOP_ON_FIRST_FAILURE: bool = True

    # Shell allowlist (v0: tests/lint/format only; keep tight)
    # Note: enforced as regex in policy.py
    SHELL_ALLOWLIST: str = (
        r"^(pytest(\s+.*)?|"
        r"python\s+-m\s+pytest(\s+.*)?|"
        r"ruff(\s+.*)?|"
        r"python\s+-m\s+ruff(\s+.*)?|"
        r"black(\s+.*)?|"
        r"python\s+-m\s+black(\s+.*)?|"
        r"isort(\s+.*)?|"
        r"python\s+-m\s+isort(\s+.*)?)$"
    )

    # Provider pricing table placeholder (USD per 1M tokens)
    # We’ll wire real tables later; v0 can run with “unknown pricing” => reject by policy if missing.
    PROVIDER_PRICING_JSON: str = "{}"


def get_settings() -> Settings:
    return Settings()

# ---- Pricing (USD) ----
# Used ONLY for preflight worst-case estimates. Set to 0.0 if you want token-only forecasting.
MODEL_PRICING_USD_PER_1K = {
    "openai": {
        # Example keys (edit as needed):
        # "gpt-4o-mini.input_per_1k": 0.0,
        # "gpt-4o-mini.output_per_1k": 0.0,
    },
    "anthropic": {
        # "claude-3-5-sonnet-20241022.input_per_1k": 0.0,
        # "claude-3-5-sonnet-20241022.output_per_1k": 0.0,
    },
}
