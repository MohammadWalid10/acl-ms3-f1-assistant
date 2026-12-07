"""providers.py - one OpenAI-compatible chat client over `requests` (Groq, OpenRouter, Ollama), and a fake.

The client retries rate limits (HTTP 429, honouring retry-after up to 60 s) and server errors, but not a
daily quota, which will not reset in a minute. It refuses a paid model before sending anything (is_free).
No error message ever contains the API key.
"""

import os
import re
import time
from dataclasses import dataclass

import requests

from llm.config import TEMPERATURE, TIMEOUT_S, api_key, is_free


class ProviderError(Exception):
    """Any failed call. The message is for the log; it never contains the API key."""


@dataclass
class ChatResponse:
    text: str
    input_tokens: int
    output_tokens: int
    tokens_estimated: bool = False


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def clean_text(text):
    """Drop reasoning blocks some open models print (<think>...</think>) and surrounding whitespace."""
    text = _THINK.sub("", text or "")
    if "<think>" in text.lower():          # unterminated block: the answer never arrived
        text = text[: text.lower().index("<think>")]
    return text.strip()


_ACCOUNT_ID = re.compile(r'"?user_id"?\s*:\s*"[^"]*"\s*,?')


def _body(resp, n):
    """Start of an error body for the log, without the account id some providers echo back."""
    return _ACCOUNT_ID.sub("", resp.text or "")[:n]


def estimate_tokens(text):
    return max(1, round(len(text) / 4))


class OpenAICompatProvider:
    def __init__(self, timeout=TIMEOUT_S, max_retries=2, backoff_s=2.0, session=None):
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.session = session or requests.Session()

    def chat(self, spec, messages, temperature=TEMPERATURE, max_tokens=None):
        if not is_free(spec) and os.environ.get("LLM_ALLOW_PAID") != "1":
            raise ProviderError(f"refused: {spec.model_id} is not a free model (set LLM_ALLOW_PAID=1 to allow)")
        key = api_key(spec)
        if spec.key_name and not key:
            raise ProviderError(f"missing API key: {spec.key_name} is not set in config.txt")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if spec.provider == "openrouter":
            headers["X-Title"] = "F1 Graph-RAG assistant"
        body = {"model": spec.model, "messages": messages, "temperature": temperature,
                "max_tokens": max_tokens or spec.max_tokens, **spec.extra}
        url = spec.base_url.rstrip("/") + "/chat/completions"

        last = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.post(url, json=body, headers=headers, timeout=self.timeout)
            except requests.RequestException as exc:
                last = ProviderError(f"{type(exc).__name__} calling {spec.provider}")
                if attempt < self.max_retries:
                    time.sleep(self.backoff_s * (attempt + 1))
                    continue
                raise last from None
            if resp.status_code == 429 or resp.status_code >= 500:
                last = ProviderError(f"HTTP {resp.status_code} from {spec.provider}: {_body(resp, 200)}")
                daily = re.search(r"per[- ]day|daily", resp.text or "", re.IGNORECASE)
                if attempt < self.max_retries and not daily:   # a daily quota will not reset in a minute
                    wait = resp.headers.get("retry-after")
                    try:
                        delay = min(float(wait), 60.0) if wait else self.backoff_s * (attempt + 1)
                    except ValueError:
                        delay = self.backoff_s * (attempt + 1)
                    time.sleep(delay)
                    continue
                raise last
            if resp.status_code != 200:
                raise ProviderError(f"HTTP {resp.status_code} from {spec.provider}: {_body(resp, 300)}")
            return self._parse(resp, messages)
        raise last or ProviderError("no response")

    @staticmethod
    def _parse(resp, messages):
        try:
            data = resp.json()
            message = data["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise ProviderError(f"malformed response: {resp.text[:200]}") from None
        text = clean_text(message.get("content") or "")
        if not text:
            if data["choices"][0].get("finish_reason") == "length":
                raise ProviderError("empty completion: the token limit was reached before the answer "
                                    "(reasoning models need a larger max_tokens)")
            raise ProviderError("empty completion")
        usage = data.get("usage") or {}
        if "prompt_tokens" in usage and "completion_tokens" in usage:
            return ChatResponse(text, int(usage["prompt_tokens"]), int(usage["completion_tokens"]))
        prompt_text = "\n".join(m["content"] for m in messages)
        return ChatResponse(text, estimate_tokens(prompt_text), estimate_tokens(text), tokens_estimated=True)


class FakeProvider:
    """Offline stand-in. `reply` is a string or a function(messages, spec) -> str. `fail` raises."""

    def __init__(self, reply="Fake answer.", fail=False, delay_s=0.0):
        self.reply = reply
        self.fail = fail
        self.delay_s = delay_s
        self.calls = []

    def chat(self, spec, messages, temperature=TEMPERATURE, max_tokens=None):
        self.calls.append((spec, messages))
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail:
            raise ProviderError(self.fail if isinstance(self.fail, str) else "fake failure")
        text = self.reply(messages, spec) if callable(self.reply) else self.reply
        prompt_text = "\n".join(m["content"] for m in messages)
        return ChatResponse(clean_text(text), estimate_tokens(prompt_text), estimate_tokens(text))


_default = None


def default_provider():
    global _default
    if _default is None:
        _default = OpenAICompatProvider()
    return _default
