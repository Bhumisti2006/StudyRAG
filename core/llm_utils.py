from __future__ import annotations

import os
import random
import re
import threading
import time
from typing import TYPE_CHECKING
from dotenv import load_dotenv

if TYPE_CHECKING:
    from google import genai
    from google.genai import types

load_dotenv()

_CLIENT: "genai.Client | None" = None
_CLIENT_LOCK = threading.Lock()


def get_genai_client():
    """Lazily initializes the Gemini client from env vars or Streamlit secrets."""
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is not None:
            return _CLIENT
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            try:
                import streamlit as st

                api_key = st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
            except Exception:
                api_key = None
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add GEMINI_API_KEY to your .env file, environment variables, or Streamlit secrets."
            )
        from google import genai

        _CLIENT = genai.Client(api_key=api_key)
        return _CLIENT

PRIMARY_MODEL = "gemini-2.5-flash"
FALLBACK_MODEL = "gemini-3.5-flash-lite"

# Enforces <= 14 requests/min across all threads (60s / 4.3s ≈ 13.95 RPM)
_RATE_LOCK = threading.Lock()
_LAST_CALL_TS = 0.0
MIN_INTERVAL_SEC = 4.3


def _wait_for_rate_slot():
    global _LAST_CALL_TS
    with _RATE_LOCK:
        now = time.monotonic()
        elapsed = now - _LAST_CALL_TS
        if elapsed < MIN_INTERVAL_SEC:
            time.sleep(MIN_INTERVAL_SEC - elapsed)
        _LAST_CALL_TS = time.monotonic()


def _extract_retry_delay(err_msg: str, default: float = 12.0) -> float:
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(err_msg), re.IGNORECASE)
    return float(match.group(1)) + 1.5 if match else default


def _build_fast_config(
    model_name: str,
    config: "types.GenerateContentConfig | None",
):
    """Disables hidden thinking tokens on gemini-2.5-flash to cut 2-5s latency per call."""
    from google.genai import types

    cfg = config.model_copy() if config is not None else types.GenerateContentConfig()
    if model_name == "gemini-2.5-flash" and getattr(cfg, "thinking_config", None) is None:
        cfg.thinking_config = types.ThinkingConfig(thinking_budget=0)
    return cfg


def generate_with_retry(
    contents,
    config: "types.GenerateContentConfig | None" = None,
    model: str = PRIMARY_MODEL,
    retries: int = 5,
):
    """Paces requests under 15 RPM globally, disables thinking overhead, and retries 429/503."""
    from google.genai.errors import ServerError, ClientError

    models_to_try = [model, FALLBACK_MODEL] if model != FALLBACK_MODEL else [model]

    for m in models_to_try:
        effective_cfg = _build_fast_config(m, config)
        for attempt in range(retries):
            _wait_for_rate_slot()
            try:
                return get_genai_client().models.generate_content(
                    model=m,
                    contents=contents,
                    config=effective_cfg,
                )
            except (ServerError, ClientError) as e:
                status = getattr(e, "code", None)
                if status in (429, 500, 503, 504) and attempt < retries - 1:
                    wait_sec = _extract_retry_delay(str(e), default=2 ** (attempt + 2))
                    time.sleep(min(wait_sec, 65.0) + random.uniform(0.3, 1.0))
                    continue
                if m == models_to_try[-1]:
                    raise
                break


def generate_stream_with_retry(
    contents,
    config: "types.GenerateContentConfig | None" = None,
    model: str = PRIMARY_MODEL,
    retries: int = 3,
):
    """Streams response tokens while respecting rate limits, retrying 429/503, and falling back if needed."""
    from google.genai.errors import ServerError, ClientError

    models_to_try = [model, FALLBACK_MODEL] if model != FALLBACK_MODEL else [model]

    for m in models_to_try:
        effective_cfg = _build_fast_config(m, config)
        for attempt in range(retries):
            _wait_for_rate_slot()
            yielded_any = False
            try:
                for chunk in get_genai_client().models.generate_content_stream(
                    model=m,
                    contents=contents,
                    config=effective_cfg,
                ):
                    if chunk.text:
                        yielded_any = True
                        yield chunk.text
                return
            except (ServerError, ClientError) as e:
                if yielded_any:
                    raise
                status = getattr(e, "code", None)
                if status in (429, 500, 503, 504) and attempt < retries - 1:
                    wait_sec = _extract_retry_delay(str(e), default=2 ** (attempt + 2))
                    time.sleep(min(wait_sec, 65.0) + random.uniform(0.3, 1.0))
                    continue
                if m == models_to_try[-1]:
                    raise
                break