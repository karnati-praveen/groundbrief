"""LLM access behind a small interface, with retry on malformed output.

Nodes never talk to a provider SDK directly. They use two methods:

- structured(schema, ...) -> a validated Pydantic object. Uses LangChain's
  `with_structured_output(schema, include_raw=True)`. If the output does not
  parse, or fails our own checks (`validate`), the problem is sent back to the
  model and it tries again, up to config.LLM_MAX_ATTEMPTS times in total.
- tool_calls(tools, ...) -> the tool calls the model wants to make. Uses
  `bind_tools`, so the model sees the tool's name, description and argument
  schema and decides the arguments.

Keeping this interface small means tests swap in a scripted fake (no keys, no
network) and the provider can change without touching the graph.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any, Protocol, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from . import config

logger = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)
Validator = Callable[[Any], list[str]]  # returns a list of problems; empty = OK


class LLMError(RuntimeError):
    """The model could not produce valid output. Nodes catch this and fall back."""


class LLMAuthError(RuntimeError):
    """The provider rejected the key, model or endpoint, so every call would fail.

    Deliberately NOT a subclass of LLMError: nodes catch LLMError to fall back,
    and must not catch this. It ends the run at the first LLM call (intake),
    before any Adzuna call is spent. The CLI reports it and exits with code 1.
    """


class LLMClient(Protocol):
    model_name: str

    def structured(self, schema: type[M], *, system: str, user: str, validate: Validator | None = None) -> M: ...

    def tool_calls(self, tools: Sequence[BaseTool], *, system: str, user: str) -> list[dict[str, Any]]: ...


def _raise_if_auth_error(exc: Exception) -> None:
    """Turn set-up errors that retrying cannot fix into LLMAuthError."""
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    name = type(exc).__name__
    if status in (401, 403) or name in {"AuthenticationError", "PermissionDeniedError"}:
        raise LLMAuthError(f"The LLM provider rejected the API key ({name}). Check your key in .env.") from exc
    # Unknown model or wrong endpoint: 404, or a 400 that names the model (e.g. "Model Not Exist").
    if status == 404 or name == "NotFoundError" or (status == 400 and "model" in str(exc).lower()):
        raise LLMAuthError(
            f"The LLM provider did not accept the model or endpoint ({name}: {str(exc)[:200]}). "
            "Check LLM_MODEL and LLM_BASE_URL in .env."
        ) from exc


def _message_text(message: Any) -> str:
    """Text of an AIMessage whether `.text` is a property (LangChain 1.x) or method."""
    if message is None:
        return ""
    text = getattr(message, "text", "")
    if isinstance(text, str):  # LangChain 1.x: a str (calling it is deprecated)
        return str(text)
    text = text() if callable(text) else text  # older LangChain: a method
    return text if isinstance(text, str) else str(getattr(message, "content", ""))


class LangChainLLM:
    """LLMClient implementation on top of any LangChain chat model."""

    def __init__(self, chat_model: Any, *, model_name: str, structured_method: str, max_attempts: int = config.LLM_MAX_ATTEMPTS):
        self._chat = chat_model
        self.model_name = model_name
        self._method = structured_method
        self._max_attempts = max_attempts

    def structured(self, schema: type[M], *, system: str, user: str, validate: Validator | None = None) -> M:
        # include_raw=True: a parsing failure comes back as data instead of an
        # exception, so we can show the model what was wrong and retry.
        runnable = self._chat.with_structured_output(schema, method=self._method, include_raw=True)
        messages: list[BaseMessage] = [SystemMessage(content=system), HumanMessage(content=user)]
        problems: list[str] = []
        for attempt in range(1, self._max_attempts + 1):
            try:
                out = runnable.invoke(messages)
            except Exception as exc:  # rate limit/timeout after the SDK's own retries, 5xx, ...
                _raise_if_auth_error(exc)
                problems = [f"API call failed: {type(exc).__name__}: {str(exc)[:200]}"]
                logger.warning("%s attempt %d/%d: %s", schema.__name__, attempt, self._max_attempts, problems[0])
                continue

            parsed, error = out.get("parsed"), out.get("parsing_error")
            if error is not None or parsed is None:
                problems = [f"The reply did not match the {schema.__name__} JSON schema: {str(error)[:300]}"]
            else:
                problems = validate(parsed) if validate else []
                if not problems:
                    return parsed

            logger.warning("%s attempt %d/%d rejected: %s", schema.__name__, attempt, self._max_attempts, "; ".join(problems))
            previous = _message_text(out.get("raw"))[:1500]
            messages = [
                *messages,
                HumanMessage(
                    content="Your previous reply was rejected:\n- " + "\n- ".join(problems)
                    + (f"\n\nPrevious reply (truncated):\n{previous}" if previous else "")
                    + "\n\nReply again with corrected output that follows every rule."
                ),
            ]
        raise LLMError(f"{schema.__name__}: no valid output after {self._max_attempts} attempts ({'; '.join(problems)})")

    def tool_calls(self, tools: Sequence[BaseTool], *, system: str, user: str) -> list[dict[str, Any]]:
        try:
            message = self._chat.bind_tools(list(tools)).invoke([SystemMessage(content=system), HumanMessage(content=user)])
        except Exception as exc:
            _raise_if_auth_error(exc)
            raise LLMError(f"Tool-calling request failed: {type(exc).__name__}: {str(exc)[:200]}") from exc
        return [{"name": call["name"], "args": dict(call.get("args") or {})} for call in (message.tool_calls or [])]


def build_llm(settings: config.Settings) -> LangChainLLM:
    """Create the chat model for the configured provider (imports are lazy)."""
    if settings.llm_provider in {"openai", "openai_compatible"}:
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise config.ConfigError(f"LLM_PROVIDER={settings.llm_provider} needs `pip install langchain-openai`.") from exc
        kwargs: dict[str, Any] = {"model": settings.llm_model, "api_key": settings.llm_api_key, "max_retries": 3, "timeout": 120}
        if settings.llm_base_url:
            kwargs["base_url"] = settings.llm_base_url   # the key is sent only to this host
        if settings.llm_temperature is not None:
            kwargs["temperature"] = settings.llm_temperature  # 0 = repeatable plans, so repeat runs hit the Adzuna cache
        if settings.llm_provider == "openai_compatible":
            # Other servers (DeepSeek, gateways) implement Chat Completions but not
            # OpenAI's newer Responses API or every request field, so stay on Chat
            # Completions and leave out `parallel_tool_calls`.
            kwargs["use_responses_api"] = False
            kwargs["disabled_params"] = {"parallel_tool_calls": None}
        chat = ChatOpenAI(**kwargs)
        # function_calling (forced tool call) is the most widely supported
        # structured-output mode across OpenAI-compatible servers.
        return LangChainLLM(chat, model_name=settings.llm_model, structured_method="function_calling")

    try:
        from langchain_anthropic import ChatAnthropic
    except ImportError as exc:
        raise config.ConfigError("Install dependencies first: `pip install -r requirements.txt`.") from exc
    kwargs: dict[str, Any] = {
        "model": settings.llm_model,
        "api_key": settings.llm_api_key,
        "max_tokens": 16000,
        "max_retries": 3,   # the SDK retries 429/5xx/timeouts with backoff
        "timeout": 120,
    }
    if settings.refusal_fallback:
        # If the model declines a request, Anthropic retries it server-side on a
        # fallback model instead of returning a refusal. Disable with
        # ANTHROPIC_REFUSAL_FALLBACK=0.
        kwargs["betas"] = ["server-side-fallback-2026-07-01"]
        kwargs["model_kwargs"] = {"extra_body": {"fallbacks": "default"}}
    chat = ChatAnthropic(**kwargs)
    # json_schema = Claude's native structured outputs (output_config.format),
    # so the reply is constrained to the Pydantic schema.
    return LangChainLLM(chat, model_name=settings.llm_model, structured_method="json_schema")
