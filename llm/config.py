"""config.py - the models the LLM layer can call, and their settings (Member 3).

Keys come from config.txt through shared/config.py (an environment variable with the same name wins), so
the LLM layer needs nothing besides the GROQ_API_KEY line every member already has. OPENROUTER_API_KEY is
optional (a fourth and fifth model family); see config.example.txt.

Every provider here speaks the OpenAI chat-completions protocol, so one client (providers.py) serves all.
Free-tier model names change: run `python -m llm.check_models` to see which ones answer.
"""
import os
from dataclasses import dataclass, field

from shared.config import GROQ_KEY_PLACEHOLDER, load_config

PROVIDERS = {
    # name: (base URL, config key holding the API key, or None)
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),  # local, no key
}
PLACEHOLDERS = {GROQ_KEY_PLACEHOLDER, "your_openrouter_api_key", ""}

DEFAULT_STYLE = "zero"    # the app's prompt style: in the comparison few-shot added ~900 input tokens and no
                          # accuracy (and made gpt-oss-120b ignore the context 7 times); the evaluation runs both
DEFAULT_VERSION = "v2"    # the improved task (section 8 of the report)
DEFAULT_MODEL = "gpt-oss-20b"  # the deployed model: the most faithful in the comparison, and prediction/explain.py's
TEMPERATURE = 0.0
MAX_TOKENS = 400
TIMEOUT_S = 60.0


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    provider: str
    model: str
    family: str
    size: str
    max_tokens: int = MAX_TOKENS
    extra: dict = field(default_factory=dict)  # provider-specific body fields, e.g. reasoning_effort

    @property
    def model_id(self):
        return f"{self.provider}:{self.model}"

    @property
    def base_url(self):
        if self.provider == "ollama":
            return os.environ.get("OLLAMA_BASE_URL", PROVIDERS["ollama"][0])
        return PROVIDERS[self.provider][0]

    @property
    def key_name(self):
        return PROVIDERS[self.provider][1]


MODELS = [
    # The comparison set: one free Groq key, two families, three sizes (all answered on 2026-12-05).
    # gpt-oss reasons before it answers; "low" keeps that short, and 1200 tokens leave room for the answer.
    ModelSpec("gpt-oss-20b", "groq", "openai/gpt-oss-20b", "OpenAI gpt-oss (open weights)", "21B MoE",
              max_tokens=1200, extra={"reasoning_effort": "low"}),
    ModelSpec("qwen3.8-27b", "groq", "qwen/qwen3.8-27b", "Alibaba Qwen 3.8", "27B",
              max_tokens=600, extra={"reasoning_effort": "none"}),
    ModelSpec("gpt-oss-120b", "groq", "openai/gpt-oss-120b", "OpenAI gpt-oss (open weights)", "117B MoE",
              max_tokens=1200, extra={"reasoning_effort": "low"}),
    # OpenRouter free models. The free tier allows about 50 requests a day in total, so run them on a subset.
    # Only ids ending in ":free" are ever sent (see is_free).
    ModelSpec("lfm-3-1.7b", "openrouter", "liquid/lfm-3-1.7b:free", "Liquid LFM 3", "1.7B",
              max_tokens=2500, extra={"reasoning": {"effort": "low"}}),
    ModelSpec("nemotron-3.5-lightning", "openrouter", "nvidia/nemotron-3.5-lightning:free",
              "NVIDIA Nemotron 3.5", "undisclosed", max_tokens=1200),
    ModelSpec("gemma-4-31b", "openrouter", "google/gemma-4-31b-it:free", "Google Gemma 4", "31B"),
    # Local, no key and no limits (needs `ollama pull <model>`).
    ModelSpec("ollama-llama3.2-3b", "ollama", "llama3.2:3b", "Meta Llama 3.2 (local)", "3B"),
]
COMPARE = ["gpt-oss-20b", "qwen3.8-27b", "gpt-oss-120b"]


def is_free(spec):
    """True when a call cannot be billed: Groq's free plan, local Ollama, or an OpenRouter ':free' model.

    A paid OpenRouter model is refused unless LLM_ALLOW_PAID=1 is set, so a typo or a renamed free model
    can never spend credit.
    """
    if spec.provider == "openrouter":
        return spec.model.endswith(":free")
    return True


def get_model(name):
    """A ModelSpec by alias, by model_id ("groq:openai/gpt-oss-20b") or by model ("openai/gpt-oss-20b")."""
    if isinstance(name, ModelSpec):
        return name
    for spec in MODELS:
        if name in (spec.alias, spec.model_id, spec.model):
            return spec
    raise KeyError(f"unknown model {name!r}; known: {', '.join(s.alias for s in MODELS)}")


def api_key(spec, config=None):
    """The key for spec's provider, or None (no key needed, missing, or still the example placeholder)."""
    if spec.key_name is None:
        return None
    config = load_config() if config is None else config
    value = os.environ.get(spec.key_name, "").strip() or config.get(spec.key_name, "").strip()
    return None if value in PLACEHOLDERS else value


def has_key(spec, config=None):
    return spec.key_name is None or api_key(spec, config) is not None
