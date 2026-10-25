"""Moderation-failure persistence cleanup (noabot).

Incident pattern (2026-09-12, 2026-10-25): a fresh exec/web result that trips
provider moderation must not persist, or it rides the egress trim's
keep-recent window and blackholes every later turn of the session.
After a moderation-blocked turn, this turn's tool payloads are replaced with
a withheld-placeholder before persistence; earlier history and non-moderation
errors are untouched.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.runner_helpers import make_run_spec
from nanobot.agent.runner import AgentRunner
from nanobot.config.schema import AgentDefaults
from nanobot.providers.base import LLMProvider, LLMResponse, ToolCallRequest

_MAX = AgentDefaults().max_tool_result_chars

_POISON = "25177 Dujltqzv/Some-Many-Books " + "x" * 500


@pytest.mark.asyncio
async def test_moderation_failure_withholds_current_turn_tool_payloads() -> None:
    provider = MagicMock(spec=LLMProvider)
    calls = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="c1", name="exec", arguments={"command": "x"})],
            )
        return LLMResponse(
            content="Error: {'code': 'data_inspection_failed'}",
            finish_reason="error",
            error_code="data_inspection_failed",
        )

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value=_POISON)

    result = await AgentRunner().run(make_run_spec(
        provider,
        initial_messages=[
            {"role": "system", "content": "system"},
            {"role": "user", "content": "older question"},
            {"role": "assistant", "content": "older answer"},
            {"role": "tool", "tool_call_id": "c0", "name": "web_search", "content": "OLD SCRAPE"},
            {"role": "user", "content": "current question"},
        ],
        tools=tools,
        model="test-model",
        max_iterations=3,
        max_tool_result_chars=_MAX,
    ))

    assert result.stop_reason == "error"
    current_turn = {
        m["tool_call_id"]: m["content"]
        for m in result.messages
        if m.get("role") == "tool"
    }
    assert current_turn["c1"] == AgentRunner._MODERATION_WITHHELD_MESSAGE
    # history before the current user message stays intact
    assert current_turn["c0"] == "OLD SCRAPE"


@pytest.mark.asyncio
async def test_non_moderation_error_keeps_tool_payloads() -> None:
    provider = MagicMock(spec=LLMProvider)
    calls = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="c1", name="exec", arguments={"command": "x"})],
            )
        return LLMResponse(
            content="Error: {'code': 'invalid_parameter'}",
            finish_reason="error",
            error_code="invalid_parameter",
            error_kind="invalid_request",
        )

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value=_POISON)

    result = await AgentRunner().run(make_run_spec(
        provider,
        initial_messages=[
            {"role": "system", "content": "system"},
            {"role": "user", "content": "current question"},
        ],
        tools=tools,
        model="test-model",
        max_iterations=3,
        max_tool_result_chars=_MAX,
    ))

    assert result.stop_reason == "error"
    tool_msgs = [m for m in result.messages if m.get("role") == "tool"]
    assert tool_msgs and tool_msgs[-1]["content"] == _POISON
