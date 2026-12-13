"""LangChainLLM: retry on malformed output, validator feedback, auth errors, tool calls.

Uses a stub chat model that mimics LangChain's `with_structured_output(include_raw=True)`
return shape: {"raw": AIMessage, "parsed": model | None, "parsing_error": Exception | None}.
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from scout.llm import LangChainLLM, LLMAuthError, LLMError
from scout.schemas import BroadenSuggestion


class StubRunnable:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.seen = []

    def invoke(self, messages):
        self.seen.append(list(messages))
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


class StubChat:
    def __init__(self, outputs=(), tool_message=None, tool_error=None):
        self.runnable = StubRunnable(outputs)
        self.tool_message = tool_message
        self.tool_error = tool_error
        self.method = None

    def with_structured_output(self, schema, method, include_raw):
        assert include_raw is True
        self.method = method
        return self.runnable

    def bind_tools(self, tools):
        chat = self

        class Bound:
            def invoke(self, messages):
                if chat.tool_error:
                    raise chat.tool_error
                return chat.tool_message

        return Bound()


GOOD = BroadenSuggestion(extra_title_variants=["BI Analyst"], rationale="close substitute")


def ok(parsed):
    return {"raw": AIMessage(content="{...}"), "parsed": parsed, "parsing_error": None}


def malformed(text="not json"):
    return {"raw": AIMessage(content=text), "parsed": None, "parsing_error": ValueError("Invalid JSON")}


def make(outputs, **kwargs):
    chat = StubChat(outputs, **kwargs)
    return LangChainLLM(chat, model_name="stub", structured_method="json_schema", max_attempts=3), chat


def test_valid_output_first_time():
    llm, chat = make([ok(GOOD)])
    assert llm.structured(BroadenSuggestion, system="s", user="u") == GOOD
    assert chat.method == "json_schema"


def test_malformed_output_is_retried_with_feedback():
    llm, chat = make([malformed("oops"), ok(GOOD)])
    assert llm.structured(BroadenSuggestion, system="s", user="u") == GOOD
    retry_messages = chat.runnable.seen[1]
    assert isinstance(retry_messages[-1], HumanMessage)
    assert "did not match the BroadenSuggestion JSON schema" in retry_messages[-1].content
    assert "oops" in retry_messages[-1].content  # the model sees what it sent


def test_validator_problems_trigger_a_retry():
    bad = BroadenSuggestion(extra_title_variants=[], rationale="")
    llm, chat = make([ok(bad), ok(GOOD)])
    result = llm.structured(
        BroadenSuggestion, system="s", user="u",
        validate=lambda o: [] if o.extra_title_variants else ["give at least one title"],
    )
    assert result == GOOD
    assert "give at least one title" in chat.runnable.seen[1][-1].content


def test_gives_up_after_max_attempts():
    llm, chat = make([malformed()] * 3)
    with pytest.raises(LLMError, match="after 3 attempts"):
        llm.structured(BroadenSuggestion, system="s", user="u")
    assert len(chat.runnable.seen) == 3


def test_transient_api_error_is_retried():
    class RateLimitError(Exception):
        status_code = 429

    llm, _ = make([RateLimitError("slow down"), ok(GOOD)])
    assert llm.structured(BroadenSuggestion, system="s", user="u") == GOOD


def test_auth_error_stops_immediately():
    class AuthenticationError(Exception):
        status_code = 401

    llm, chat = make([AuthenticationError("bad key"), ok(GOOD)])
    with pytest.raises(LLMAuthError):
        llm.structured(BroadenSuggestion, system="s", user="u")
    assert len(chat.runnable.seen) == 1


def test_unknown_model_or_endpoint_stops_immediately():
    class NotFoundError(Exception):
        status_code = 404

    class BadRequestError(Exception):
        status_code = 400

    for error in (NotFoundError("no such route"), BadRequestError("Model Not Exist")):
        llm, chat = make([error, ok(GOOD)])
        with pytest.raises(LLMAuthError, match="LLM_MODEL and LLM_BASE_URL"):
            llm.structured(BroadenSuggestion, system="s", user="u")
        assert len(chat.runnable.seen) == 1


def test_setup_errors_are_not_caught_as_ordinary_llm_errors():
    # Nodes fall back on LLMError; a bad key must not be swallowed by that fallback.
    assert not issubclass(LLMAuthError, LLMError)


def test_tool_calls_are_returned_as_name_and_args():
    message = AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"title": "Data Analyst"}, "id": "1"}])
    llm, _ = make([], tool_message=message)
    assert llm.tool_calls([], system="s", user="u") == [{"name": "search_jobs", "args": {"title": "Data Analyst"}}]


def test_tool_call_failure_becomes_llm_error():
    llm, _ = make([], tool_error=TimeoutError("timed out"))
    with pytest.raises(LLMError):
        llm.tool_calls([], system="s", user="u")
