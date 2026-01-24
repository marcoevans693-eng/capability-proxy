# Procedure: deterministic token and cost estimation for preflight (no provider calls).

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

try:
    import tiktoken  # type: ignore
except Exception:  # pragma: no cover
    tiktoken = None


@dataclass(frozen=True)
class TokenEstimate:
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens_cap: int
    total_tokens_est: int
    method: str
    safety_multiplier: float


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return default


def _flatten_messages(messages: List[Dict[str, Any]]) -> str:
    """
    Conservative flattening: concatenate role + content (and a few common fields).
    We intentionally do NOT try to perfectly replicate each provider’s internal formatting.
    """
    parts: List[str] = []
    for m in messages or []:
        role = str(m.get("role", ""))
        content = m.get("content", "")
        # content may be str or list (multimodal); stringify conservatively
        if isinstance(content, list):
            content_str = " ".join(str(x) for x in content)
        else:
            content_str = str(content)

        name = str(m.get("name", ""))
        parts.append(f"role={role}\nname={name}\ncontent={content_str}\n")
    return "\n".join(parts)


def _encode_len(model: str, text: str) -> Tuple[int, str]:
    """
    Returns: (token_count, encoding_used)
    """
    if tiktoken is None:
        # fallback: 1 token ~= 4 chars heuristic (very rough) + conservative bump
        approx = max(1, (len(text) // 4))
        return approx, "heuristic_4chars_per_token"

    try:
        enc = tiktoken.encoding_for_model(model)
        return len(enc.encode(text)), f"tiktoken.encoding_for_model({model})"
    except Exception:
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text)), "tiktoken.cl100k_base"


def estimate_tokens(
    *,
    provider: str,
    model: str,
    messages: List[Dict[str, Any]],
    completion_tokens_cap: int,
) -> TokenEstimate:
    """
    Deterministic, conservative token estimation.
    - OpenAI: use tiktoken model encoding when possible.
    - Anthropic: no official offline tokenizer; we approximate using cl100k_base and a higher safety multiplier.
    """
    provider_norm = (provider or "").strip().lower()
    flat = _flatten_messages(messages)

    base_tokens, enc_used = _encode_len(model, flat)

    # Add a fixed overhead per message to avoid undercounting for chat wrappers.
    # This is intentionally conservative and provider-agnostic.
    per_msg_overhead = 6
    msg_count = len(messages or [])
    overhead = per_msg_overhead * msg_count + 10  # +10 for system framing/priming

    raw_prompt = base_tokens + overhead

    if provider_norm in ("anthropic", "claude"):
        safety = 1.45  # Anthropic formatting/tool wrappers can differ; bias conservative.
        method = f"{enc_used} + overhead (anthropic conservative)"
    else:
        safety = 1.25  # OpenAI still varies by model; keep conservative.
        method = f"{enc_used} + overhead (openai conservative)"

    prompt_tokens = int(raw_prompt * safety)

    total_est = prompt_tokens + completion_tokens_cap

    return TokenEstimate(
        provider=provider_norm or "openai",
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens_cap=completion_tokens_cap,
        total_tokens_est=total_est,
        method=method,
        safety_multiplier=safety,
    )


def estimate_cost_usd(
    *,
    prompt_tokens: int,
    completion_tokens_cap: int,
    pricing: Dict[str, Dict[str, float]],
    provider: str,
    model: str,
) -> float:
    """
    pricing schema:
      pricing[provider][model+".input_per_1k"]  (USD)
      pricing[provider][model+".output_per_1k"] (USD)
    Missing keys => 0.0 (cost unknown).
    """
    provider_norm = (provider or "").strip().lower()
    prov = pricing.get(provider_norm, {})
    in_key = f"{model}.input_per_1k"
    out_key = f"{model}.output_per_1k"
    in_rate = float(prov.get(in_key, 0.0))
    out_rate = float(prov.get(out_key, 0.0))

    cost = (prompt_tokens / 1000.0) * in_rate + (completion_tokens_cap / 1000.0) * out_rate
    return float(cost)
