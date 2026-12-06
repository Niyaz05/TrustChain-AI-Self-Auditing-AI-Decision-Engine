"""OpenAI-compatible local LLM client for Ollama with token/latency tracking."""

import json
import logging
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.error import URLError
from urllib.request import urlopen

import openai
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Load environment variables from .env if present
load_dotenv()

_THREAD_LOCAL = threading.local()
_MOCK_RESPONDER: Optional[Callable[[str, str, bool], str]] = None


class LLMJSONError(Exception):
    """Raised when the LLM fails to return valid JSON after retries."""

    def __init__(self, message: str, raw_output: str = "") -> None:
        super().__init__(message)
        self.raw_output = raw_output


class LLMConnectionError(ConnectionError):
    """Raised when the local Ollama server cannot be reached."""


def set_mock_responder(
    responder: Optional[Callable[[str, str, bool], str]],
) -> None:
    """Register or clear a deterministic mock responder for tests and --dry-run."""
    global _MOCK_RESPONDER
    _MOCK_RESPONDER = responder


def get_last_usage() -> Dict[str, Any]:
    """Return usage metadata from the most recent LLM call on this thread."""
    return dict(getattr(_THREAD_LOCAL, "last_usage", {}))


def get_llm_config() -> Dict[str, Any]:
    """Read LLM configuration dynamically from environment variables."""
    load_dotenv(override=False)
    base_url = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").strip()
    api_key = os.getenv("LLM_API_KEY", "ollama").strip() or "ollama"
    model = os.getenv("LLM_MODEL", "gemma4").strip()
    timeout = float(os.getenv("LLM_TIMEOUT", "180"))
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    return {
        "base_url": base_url,
        "api_key": api_key,
        "model": model,
        "timeout": timeout,
        "temperature": temperature,
    }


def _build_client(cfg: Optional[Dict[str, Any]] = None) -> openai.OpenAI:
    """Create an OpenAI client configured only for Ollama's local endpoint."""
    config = cfg or get_llm_config()
    return openai.OpenAI(
        base_url=config["base_url"],
        api_key=config["api_key"],
        timeout=config["timeout"],
    )


def _connection_error_message(base_url: str) -> str:
    """Return a consistent, actionable connection error message."""
    return (
        f"Cannot reach Ollama at {base_url}. "
        "Run `ollama serve` and check `ollama list`."
    )


def _strip_think_and_fences(raw: str) -> str:
    """Remove <think>...</think> reasoning blocks and markdown code fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE)
    cleaned = cleaned.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def extract_json_object(raw: str) -> Dict[str, Any]:
    """Extract and parse the outermost JSON object from an LLM response."""
    cleaned = _strip_think_and_fences(raw)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object boundaries '{...}' found in response.")

    candidate = cleaned[start : end + 1]
    parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object, got {type(parsed).__name__}.")
    return parsed


def _estimate_tokens(text: str) -> int:
    """Estimate token count from character length (~4 chars/token)."""
    return max(1, (len(text) + 3) // 4) if text else 0


def _extract_usage(
    response: Any,
    messages: List[Dict[str, str]],
    content: str,
) -> Tuple[int, int, bool]:
    """Read token counts from response.usage or fall back to character estimates."""
    usage_obj = getattr(response, "usage", None)
    prompt_tokens = getattr(usage_obj, "prompt_tokens", None) if usage_obj else None
    completion_tokens = (
        getattr(usage_obj, "completion_tokens", None) if usage_obj else None
    )
    if (
        isinstance(prompt_tokens, int)
        and isinstance(completion_tokens, int)
        and prompt_tokens > 0
        and completion_tokens >= 0
    ):
        return prompt_tokens, completion_tokens, False

    prompt_text = "\n".join(m.get("content", "") for m in messages)
    return _estimate_tokens(prompt_text), _estimate_tokens(content), True


def ping(timeout: float = 3.0) -> bool:
    """Return True if the configured Ollama server is reachable (or mock is active)."""
    if _MOCK_RESPONDER is not None:
        return True
    cfg = get_llm_config()
    base_url = cfg["base_url"].rstrip("/")
    models_url = f"{base_url}/models"
    try:
        with urlopen(models_url, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except (URLError, OSError, ValueError) as exc:
        logger.debug("Ollama ping failed at %s: %s", models_url, exc)
        return False


def _call_completion(
    client: Optional[openai.OpenAI],
    model: str,
    temperature: float,
    messages: List[Dict[str, str]],
    use_json_format: bool,
) -> Tuple[str, int, int, bool]:
    """Execute a chat completion call and return (content, prompt_tokens, completion_tokens, estimated)."""
    if _MOCK_RESPONDER is not None:
        sys_msg = next((m["content"] for m in messages if m["role"] == "system"), "")
        usr_msg = "\n".join(m["content"] for m in messages if m["role"] == "user")
        content = _MOCK_RESPONDER(sys_msg, usr_msg, use_json_format)
        prompt_text = "\n".join(m.get("content", "") for m in messages)
        return content, _estimate_tokens(prompt_text), _estimate_tokens(content), True

    assert client is not None
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if use_json_format:
        kwargs["response_format"] = {"type": "json_object"}

    try:
        response = client.chat.completions.create(**kwargs)
    except openai.APIConnectionError as exc:
        cfg = get_llm_config()
        raise LLMConnectionError(_connection_error_message(cfg["base_url"])) from exc
    except openai.BadRequestError as exc:
        if use_json_format and "response_format" in str(exc).lower():
            logger.info("Server rejected response_format; retrying without it.")
            kwargs.pop("response_format", None)
            try:
                response = client.chat.completions.create(**kwargs)
            except openai.APIConnectionError as conn_exc:
                cfg = get_llm_config()
                raise LLMConnectionError(
                    _connection_error_message(cfg["base_url"])
                ) from conn_exc
        else:
            raise

    content = response.choices[0].message.content or ""
    p_tok, c_tok, estimated = _extract_usage(response, messages, content)
    return content, p_tok, c_tok, estimated


def chat_json_with_meta(
    system: str, user: str, max_retries: int = 3
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Call the local LLM, parse JSON with retries, and return (parsed_dict, meta)."""
    cfg = get_llm_config()
    client = None if _MOCK_RESPONDER is not None else _build_client(cfg)
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    t0 = time.perf_counter()
    last_raw = ""
    last_error = ""
    attempts = max(1, max_retries)
    use_json_format = True
    total_prompt_tokens = 0
    total_completion_tokens = 0
    any_estimated = False

    for attempt in range(1, attempts + 1):
        try:
            raw, p_tok, c_tok, est = _call_completion(
                client=client,
                model=cfg["model"],
                temperature=cfg["temperature"],
                messages=messages,
                use_json_format=use_json_format,
            )
        except openai.BadRequestError as exc:
            if use_json_format:
                logger.warning(
                    "JSON response_format error on attempt %d (%s); disabling.",
                    attempt,
                    exc,
                )
                use_json_format = False
                raw, p_tok, c_tok, est = _call_completion(
                    client=client,
                    model=cfg["model"],
                    temperature=cfg["temperature"],
                    messages=messages,
                    use_json_format=False,
                )
            else:
                raise

        total_prompt_tokens += p_tok
        total_completion_tokens += c_tok
        any_estimated = any_estimated or est
        last_raw = raw

        try:
            parsed = extract_json_object(raw)
            meta = {
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "latency_s": round(time.perf_counter() - t0, 4),
                "retries": attempt - 1,
                "estimated": any_estimated,
                "raw_output": raw,
            }
            _THREAD_LOCAL.last_usage = {
                k: v for k, v in meta.items() if k != "raw_output"
            }
            return parsed, meta
        except (ValueError, json.JSONDecodeError) as exc:
            last_error = str(exc)
            logger.warning(
                "JSON parse failed on attempt %d/%d: %s", attempt, attempts, last_error
            )
            # Keep retry prompt compact so we never overflow Ollama's 4096-token context
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {
                    "role": "user",
                    "content": (
                        "Your previous reply was not valid JSON "
                        f"(parse error: {last_error}). "
                        "Return ONLY a compact, valid JSON object with concise strings and no truncation."
                    ),
                },
            ]

    _THREAD_LOCAL.last_usage = {
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "latency_s": round(time.perf_counter() - t0, 4),
        "retries": attempts - 1,
        "estimated": any_estimated,
    }
    raise LLMJSONError(
        f"Failed to obtain valid JSON from {cfg['model']} after {attempts} attempts: {last_error}",
        raw_output=last_raw,
    )


def chat_json(system: str, user: str, max_retries: int = 3) -> Dict[str, Any]:
    """Call the local LLM and robustly parse a JSON object from its reply."""
    parsed, _ = chat_json_with_meta(system=system, user=user, max_retries=max_retries)
    return parsed


def chat_text_with_meta(system: str, user: str) -> Tuple[str, Dict[str, Any]]:
    """Call the local LLM for free text and return (cleaned_text, usage_meta)."""
    cfg = get_llm_config()
    client = None if _MOCK_RESPONDER is not None else _build_client(cfg)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    t0 = time.perf_counter()
    raw, p_tok, c_tok, est = _call_completion(
        client=client,
        model=cfg["model"],
        temperature=cfg["temperature"],
        messages=messages,
        use_json_format=False,
    )
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE)
    meta = {
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "latency_s": round(time.perf_counter() - t0, 4),
        "retries": 0,
        "estimated": est,
        "raw_output": raw,
    }
    _THREAD_LOCAL.last_usage = {k: v for k, v in meta.items() if k != "raw_output"}
    return cleaned.strip(), meta


def chat_text(system: str, user: str) -> str:
    """Call the local LLM for a free-text response."""
    text, _ = chat_text_with_meta(system=system, user=user)
    return text
