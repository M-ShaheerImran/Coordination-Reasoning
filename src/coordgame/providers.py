from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass

ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "qwen": "DASHSCOPE_API_KEY",
}

BASE_URL = {
    "deepseek": "https://api.deepseek.com",
    "qwen": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
}

RETRY_NAMES = {"APIConnectionError", "APITimeoutError", "ConnectionError", "TimeoutError", "ReadTimeout"}


@dataclass
class Reply:
    text: str
    trace: str = ""
    reasoning_tokens: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency: float = 0.0
    finish: str | None = None


def retryable(exc):
    status = getattr(exc, "status_code", None)
    if status is not None:
        return status in (408, 409, 429) or status >= 500
    return type(exc).__name__ in RETRY_NAMES


def call_with_retry(fn, attempts=5, base=2.0):
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:
            if i == attempts - 1 or not retryable(exc):
                raise
            time.sleep(base * 2**i + random.random())


def _extra(obj, name):
    value = getattr(obj, name, None)
    if value is None:
        value = (getattr(obj, "model_extra", None) or {}).get(name)
    return value


def _reasoning_tokens(usage):
    details = getattr(usage, "completion_tokens_details", None)
    return getattr(details, "reasoning_tokens", None)


class Provider:
    def __init__(self, family, client=None):
        self.family = family
        self._client = client

    def complete(self, prompt, level, ctx=None):
        raise NotImplementedError


class AnthropicProvider(Provider):
    def client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(
                api_key=os.environ[ENV["anthropic"]], timeout=180, max_retries=0
            )
        return self._client

    def complete(self, prompt, level, ctx=None):
        params = dict(self.family.levels[level])
        t0 = time.monotonic()
        response = call_with_retry(
            lambda: self.client().messages.create(
                model=self.family.model,
                max_tokens=self.family.max_tokens,
                messages=[{"role": "user", "content": prompt}],
                **params,
            )
        )
        blocks = response.content
        text = "".join(b.text for b in blocks if getattr(b, "type", None) == "text")
        trace = "\n".join(
            (getattr(b, "thinking", None) or "") for b in blocks if getattr(b, "type", None) == "thinking"
        ).strip()
        usage = response.usage
        return Reply(
            text=text,
            trace=trace,
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            latency=time.monotonic() - t0,
            finish=getattr(response, "stop_reason", None),
        )


class ChatProvider(Provider):
    def __init__(self, family, client=None):
        super().__init__(family, client)
        self.token_param = "max_completion_tokens" if family.provider == "openai" else "max_tokens"
        self.stream = family.provider == "qwen"

    def client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=os.environ[ENV[self.family.provider]],
                base_url=self.family.base_url or BASE_URL.get(self.family.provider),
                timeout=180,
                max_retries=0,
            )
        return self._client

    def _request(self, prompt, level):
        params = dict(self.family.levels[level])
        params[self.token_param] = self.family.max_tokens
        return {
            "model": self.family.model,
            "messages": [{"role": "user", "content": prompt}],
            **params,
        }

    def complete(self, prompt, level, ctx=None):
        kwargs = self._request(prompt, level)
        t0 = time.monotonic()
        if self.stream:
            text, trace, usage, finish = call_with_retry(lambda: self._consume(kwargs))
        else:
            response = call_with_retry(lambda: self.client().chat.completions.create(**kwargs))
            message = response.choices[0].message
            text = message.content or ""
            trace = _extra(message, "reasoning_content") or ""
            usage = response.usage
            finish = response.choices[0].finish_reason
        return Reply(
            text=text,
            trace=trace,
            reasoning_tokens=_reasoning_tokens(usage),
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
            latency=time.monotonic() - t0,
            finish=finish,
        )

    def _consume(self, kwargs):
        text, trace, usage, finish = [], [], None, None
        stream = self.client().chat.completions.create(
            stream=True, stream_options={"include_usage": True}, **kwargs
        )
        for chunk in stream:
            if getattr(chunk, "usage", None):
                usage = chunk.usage
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            piece = _extra(choice.delta, "reasoning_content")
            if piece:
                trace.append(piece)
            if choice.delta.content:
                text.append(choice.delta.content)
            if choice.finish_reason:
                finish = choice.finish_reason
        return "".join(text), "".join(trace), usage, finish


def make_provider(family, client=None):
    if family.provider == "anthropic":
        return AnthropicProvider(family, client)
    return ChatProvider(family, client)


def require_keys(families):
    missing = sorted({ENV[f.provider] for f in families if not os.environ.get(ENV[f.provider])})
    if missing:
        raise RuntimeError("missing environment variables: " + ", ".join(missing))
