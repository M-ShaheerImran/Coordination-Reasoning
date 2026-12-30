from types import SimpleNamespace as NS

from coordgame.config import Family
from coordgame.providers import AnthropicProvider, ChatProvider, call_with_retry, retryable


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def anthropic_family():
    return Family(
        name="claude",
        provider="anthropic",
        model="m",
        max_tokens=100,
        levels={
            "off": {"thinking": {"type": "disabled"}},
            "high": {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}},
        },
    )


def test_anthropic_passes_level_params_and_reads_blocks():
    response = NS(
        content=[NS(type="thinking", thinking="plan"), NS(type="text", text="Opera")],
        usage=NS(input_tokens=10, output_tokens=20),
        stop_reason="end_turn",
    )
    messages = FakeMessages(response)
    provider = AnthropicProvider(anthropic_family(), client=NS(messages=messages))
    reply = provider.complete("hi", "high")
    assert messages.kwargs["output_config"] == {"effort": "high"}
    assert messages.kwargs["thinking"] == {"type": "adaptive"}
    assert messages.kwargs["max_tokens"] == 100
    assert reply.text == "Opera" and reply.trace == "plan"
    assert (reply.input_tokens, reply.output_tokens, reply.finish) == (10, 20, "end_turn")
    provider.complete("hi", "off")
    assert messages.kwargs["thinking"] == {"type": "disabled"}
    assert "output_config" not in messages.kwargs


def chat_family(provider, levels):
    return Family(name="f", provider=provider, model="m", max_tokens=50, levels=levels)


class FakeCompletions:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def test_openai_uses_max_completion_tokens_and_reads_reasoning_tokens():
    message = NS(content="Football", model_extra={})
    response = NS(
        choices=[NS(message=message, finish_reason="stop")],
        usage=NS(prompt_tokens=7, completion_tokens=30, completion_tokens_details=NS(reasoning_tokens=25)),
    )
    completions = FakeCompletions(response)
    client = NS(chat=NS(completions=completions))
    family = chat_family("openai", {"off": {"reasoning_effort": "minimal"}})
    reply = ChatProvider(family, client=client).complete("hi", "off")
    assert completions.kwargs["reasoning_effort"] == "minimal"
    assert completions.kwargs["max_completion_tokens"] == 50
    assert "max_tokens" not in completions.kwargs
    assert reply.reasoning_tokens == 25 and reply.trace == ""


def test_deepseek_reads_reasoning_content_and_forwards_extra_body():
    message = NS(content="Opera", model_extra={"reasoning_content": "they will repeat"})
    response = NS(
        choices=[NS(message=message, finish_reason="stop")],
        usage=NS(prompt_tokens=7, completion_tokens=30, completion_tokens_details=None),
    )
    completions = FakeCompletions(response)
    client = NS(chat=NS(completions=completions))
    family = chat_family("deepseek", {"off": {"extra_body": {"thinking": {"type": "disabled"}}}})
    reply = ChatProvider(family, client=client).complete("hi", "off")
    assert completions.kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
    assert completions.kwargs["max_tokens"] == 50
    assert reply.trace == "they will repeat"


def test_qwen_streams_and_joins_chunks():
    def chunk(content=None, reasoning=None, finish=None, usage=None):
        delta = NS(content=content, model_extra={"reasoning_content": reasoning} if reasoning else {})
        choices = [NS(delta=delta, finish_reason=finish)] if (content or reasoning or finish) else []
        return NS(choices=choices, usage=usage)

    usage = NS(prompt_tokens=5, completion_tokens=9, completion_tokens_details=NS(reasoning_tokens=4))
    chunks = [chunk(reasoning="they "), chunk(reasoning="repeat"), chunk(content="Opera"), chunk(finish="stop"), chunk(usage=usage)]
    seen = {}

    class Completions:
        def create(self, **kwargs):
            seen.update(kwargs)
            return iter(chunks)

    client = NS(chat=NS(completions=Completions()))
    family = chat_family("qwen", {"on": {"extra_body": {"enable_thinking": True}}})
    reply = ChatProvider(family, client=client).complete("hi", "on")
    assert seen["stream"] is True and seen["extra_body"] == {"enable_thinking": True}
    assert reply.text == "Opera" and reply.trace == "they repeat"
    assert reply.reasoning_tokens == 4 and reply.output_tokens == 9 and reply.finish == "stop"


def test_retryable_classification():
    assert retryable(NS(status_code=429))
    assert retryable(NS(status_code=503))
    assert not retryable(NS(status_code=400))
    assert not retryable(NS(status_code=401))
    assert not retryable(ValueError("x"))


def test_call_with_retry_recovers(monkeypatch):
    monkeypatch.setattr("coordgame.providers.time.sleep", lambda s: None)
    calls = {"n": 0}

    class Boom(Exception):
        status_code = 429

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise Boom()
        return "ok"

    assert call_with_retry(flaky) == "ok"
    assert calls["n"] == 3
