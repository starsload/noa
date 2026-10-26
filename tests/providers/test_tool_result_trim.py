"""Egress trim of stale bulk tool results (noabot moderation fix).

Live incident: accumulated web scrapes and ops dumps in the shared session
replay eventually tripped Aliyun MaaS input moderation deterministically,
blocking every turn.  Stale bulk payloads must not reach the provider, while
persistence, the freshest results, and short tool outputs stay intact.
"""

from __future__ import annotations

import pytest

from nanobot.providers.base import LLMProvider

_LONG = "page text " + "x" * 600


def _tool(idx: int, name: str = "web_search", content: str = _LONG) -> dict:
    return {"role": "tool", "tool_call_id": f"call_{idx}", "name": name, "content": content}


def _build(n: int, name: str = "web_search", content: str = _LONG) -> list[dict]:
    messages: list[dict] = []
    for i in range(n):
        messages.append({"role": "user", "content": f"msg {i}"})
        messages.append(_tool(i, name, content))
    return messages


def test_stale_web_results_trimmed_all_names() -> None:
    trimmed = LLMProvider.trim_stale_tool_results(_build(12))
    tools = [m for m in trimmed if m.get("role") == "tool"]
    stale = tools[: -LLMProvider._TOOL_TRIM_KEEP_RECENT]
    fresh = tools[-LLMProvider._TOOL_TRIM_KEEP_RECENT:]
    assert all(m["content"] == LLMProvider._TOOL_TRIM_PLACEHOLDER for m in stale)
    assert all(m["content"] == _LONG for m in fresh)


def test_trimmed_output_carries_no_original_text() -> None:
    messages = _build(12)
    messages[1]["content"] = "sensitive-spam-page-body " + "y" * 600
    trimmed = LLMProvider.trim_stale_tool_results(messages)
    flat = "\n".join(str(m.get("content", "")) for m in trimmed)
    assert "sensitive-spam-page-body" not in flat


def test_short_non_web_tool_results_survive_anywhere() -> None:
    messages = _build(12, name="exec", content="ok")
    assert LLMProvider.trim_stale_tool_results(messages) == messages


def test_stale_long_non_web_tool_results_trimmed() -> None:
    messages = _build(12, name="exec")
    trimmed = LLMProvider.trim_stale_tool_results(messages)
    tools = [m for m in trimmed if m.get("role") == "tool"]
    stale = tools[: -LLMProvider._TOOL_TRIM_KEEP_RECENT]
    fresh = tools[-LLMProvider._TOOL_TRIM_KEEP_RECENT:]
    assert all(m["content"] == LLMProvider._TOOL_TRIM_PLACEHOLDER for m in stale)
    assert all(m["content"] == _LONG for m in fresh)


def test_short_history_returned_unchanged() -> None:
    messages = _build(LLMProvider._TOOL_TRIM_KEEP_RECENT)
    assert LLMProvider.trim_stale_tool_results(messages) == messages


def test_input_list_not_mutated() -> None:
    messages = _build(12)
    original_first = messages[1]["content"]
    LLMProvider.trim_stale_tool_results(messages)
    assert messages[1]["content"] == original_first


def test_tool_name_kept_for_continuity() -> None:
    messages = _build(12, name="web_fetch")
    trimmed = LLMProvider.trim_stale_tool_results(messages)
    tools = [m for m in trimmed if m.get("role") == "tool"]
    stale = tools[: -LLMProvider._TOOL_TRIM_KEEP_RECENT]
    assert all(m.get("name") == "web_fetch" for m in stale)
    assert all(m["content"] == LLMProvider._TOOL_TRIM_PLACEHOLDER for m in stale)


def test_keep_recent_override_and_strip_all() -> None:
    messages = _build(10, name="exec", content="ok")  # short output: survives bulk policy
    keep2 = LLMProvider.trim_stale_tool_results(messages, keep_recent=2)
    # short non-web results are only dropped under strip_all, at any keep
    assert all(m["content"] == "ok" for m in keep2 if m.get("role") == "tool")
    all_out = LLMProvider.trim_stale_tool_results(messages, keep_recent=0, strip_all=True)
    tools = [m for m in all_out if m.get("role") == "tool"]
    assert tools
    assert all(m["content"] == LLMProvider._TOOL_TRIM_PLACEHOLDER for m in tools)


def _moderation_error():
    from nanobot.providers.base import LLMResponse

    return LLMResponse(
        content="Error: {'code': 'data_inspection_failed'}",
        finish_reason="error",
        error_code="data_inspection_failed",
    )


@pytest.mark.asyncio
async def test_density_fallback_thins_and_succeeds() -> None:
    from nanobot.providers.openai_compat_provider import OpenAICompatProvider

    provider = OpenAICompatProvider(api_key="k", api_base="https://example.com/v1")
    messages = [{"role": "user", "content": "hi"}] + _build(10)
    seen: list[int] = []

    async def fake_call(**kw):
        from nanobot.providers.base import LLMResponse

        msgs = kw["messages"]
        seen.append(sum(1 for m in msgs if m.get("content") == LLMProvider._TOOL_TRIM_PLACEHOLDER))
        # succeeds once enough payloads were withheld
        if seen[-1] >= 1:
            return LLMResponse(content="recovered", tool_calls=[])
        return _moderation_error()  # type: ignore[return-value]

    out = await provider._moderation_density_fallback(
        fake_call, {"messages": messages}, _moderation_error()
    )
    assert out is not None
    assert out.content == "recovered"


@pytest.mark.asyncio
async def test_density_fallback_gives_up_on_real_rejection() -> None:
    from nanobot.providers.openai_compat_provider import OpenAICompatProvider

    provider = OpenAICompatProvider(api_key="k", api_base="https://example.com/v1")
    messages = [{"role": "user", "content": "hi"}] + _build(10)

    async def always_error(**kw):
        return _moderation_error()

    out = await provider._moderation_density_fallback(
        always_error, {"messages": messages}, _moderation_error()
    )
    assert out is None


@pytest.mark.asyncio
async def test_density_fallback_ignores_non_moderation_errors() -> None:
    from nanobot.providers.base import LLMResponse
    from nanobot.providers.openai_compat_provider import OpenAICompatProvider

    provider = OpenAICompatProvider(api_key="k", api_base="https://example.com/v1")
    calls = 0

    async def never(**kw):
        nonlocal calls
        calls += 1

    resp = LLMResponse(content="Error: boom", finish_reason="error", error_code="oops")
    out = await provider._moderation_density_fallback(never, {"messages": [{"role": "user", "content": "x"}]}, resp)
    assert out is None
    assert calls == 0
