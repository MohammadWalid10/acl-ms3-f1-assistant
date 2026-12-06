"""answer.py - grounded answers, the side-by-side model comparison, and a model call for the explanations.

    from llm.answer import answer, compare_models
    result = answer(ctx, "gpt-oss-20b")                            # one model (an LLMResult)
    left, right = compare_models(ctx, "gpt-oss-20b", "qwen3.8-27b")  # the same prompt to both

Rules applied before any model is called (brief 3.a):
- intent out_of_scope        -> the fixed refusal, no LLM call;
- intent podium_prediction   -> a routing note: the app opens the prediction view (prediction/explain.py);
- retrieve() said "missing"  -> ask the user for it, no LLM call;
- no rows                    -> "The knowledge graph has no data for that question.", no LLM call;
- no key or a failed call    -> error "API connection error"; the answer is the rows read out (fallback.py).

For the podium explanation (Member 2's prediction/explain.py), explain_call has the same shape as its
call_groq, so the app can word an explanation with any model here:
    explain(values, local, facts, model="qwen3.8-27b", call=explain_call)
"""
import time
from concurrent.futures import ThreadPoolExecutor

from llm.config import DEFAULT_STYLE, DEFAULT_VERSION, TEMPERATURE, get_model
from llm.contract import (API_ERROR_TEXT, INTENT_OUT_OF_SCOPE, INTENT_PODIUM_PREDICTION, NO_DATA_TEXT,
                          PREDICTION_ROUTE_TEXT, REFUSAL_TEXT, LLMResult, normalize_ctx)
from llm.fallback import read_rows
from llm.prompts import build_messages, render_prompt
from llm.providers import ProviderError, default_provider


def clarify_text(missing):
    return f"To answer that I need {missing}. Which one do you mean?"


def no_call(spec, text, outcome, style, version):
    return LLMResult(answer=text, model_id=spec.model_id, prompt="", latency_s=0.0, input_tokens=0,
                     output_tokens=0, model_alias=spec.alias, style=style, prompt_version=version,
                     outcome=outcome)


def precheck(ctx, spec, style, version):
    """The answers that need no model, or None when the model must be called. ctx is normalised."""
    if ctx["intent"] == INTENT_OUT_OF_SCOPE:
        return no_call(spec, REFUSAL_TEXT, "refusal", style, version)
    if ctx["intent"] == INTENT_PODIUM_PREDICTION:
        return no_call(spec, PREDICTION_ROUTE_TEXT, "prediction_route", style, version)
    if ctx["missing"]:
        return no_call(spec, clarify_text(ctx["missing"]), "clarify", style, version)
    if not ctx["rows"]:
        return no_call(spec, NO_DATA_TEXT, "no_data", style, version)
    return None


def call_model(spec, messages, fallback_text, provider=None, style="", version="", temperature=TEMPERATURE):
    """Send prepared messages to one model. Never raises: a failure becomes the fallback result."""
    provider = provider or default_provider()
    prompt = render_prompt(messages)
    start = time.perf_counter()
    try:
        reply = provider.chat(spec, messages, temperature=temperature)
    except Exception as failure:  # ProviderError, or a bug in a provider: the chat must go on either way
        detail = str(failure) if isinstance(failure, ProviderError) else f"{type(failure).__name__}: {failure}"
        return LLMResult(answer=fallback_text, model_id=spec.model_id, prompt=prompt,
                         latency_s=round(time.perf_counter() - start, 3), input_tokens=0, output_tokens=0,
                         error=API_ERROR_TEXT, used_fallback=True, model_alias=spec.alias, style=style,
                         prompt_version=version, llm_called=True, error_detail=detail, outcome="fallback")
    return LLMResult(answer=reply.text, model_id=spec.model_id, prompt=prompt,
                     latency_s=round(time.perf_counter() - start, 3), input_tokens=reply.input_tokens,
                     output_tokens=reply.output_tokens, model_alias=spec.alias, style=style,
                     prompt_version=version, llm_called=True, tokens_estimated=reply.tokens_estimated,
                     outcome="llm")


def answer(ctx, model, style=DEFAULT_STYLE, version=DEFAULT_VERSION, provider=None):
    spec = get_model(model)
    c = normalize_ctx(ctx)
    early = precheck(c, spec, style, version)
    if early:
        return early
    messages = build_messages(c, style=style, version=version)
    return call_model(spec, messages, read_rows(c), provider=provider, style=style, version=version)


def compare_models(ctx, model_a, model_b, style=DEFAULT_STYLE, version=DEFAULT_VERSION, provider=None,
                   parallel=True):
    """Build the prompt once and send the identical messages to both models (brief 3.c).

    Both results carry the same prompt, so the log shows the comparison is fair. With parallel=True the two
    calls run at the same time; each result still reports its own latency.
    """
    spec_a, spec_b = get_model(model_a), get_model(model_b)
    c = normalize_ctx(ctx)
    early_a = precheck(c, spec_a, style, version)
    if early_a:
        return early_a, precheck(c, spec_b, style, version)
    messages = build_messages(c, style=style, version=version)
    fallback_text = read_rows(c)

    def run(spec):
        return call_model(spec, messages, fallback_text, provider=provider, style=style, version=version)

    if parallel:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.submit(run, spec_a), pool.submit(run, spec_b)
            return first.result(), second.result()
    return run(spec_a), run(spec_b)


def explain_call(prompt, model, provider=None):
    """prediction.explain's `call` contract: one prompt string in, {"text", "input_tokens", "output_tokens"}
    out, and an exception on any failure (explain() then shows "API connection error" and its fallback)."""
    spec = get_model(model)
    reply = (provider or default_provider()).chat(spec, [{"role": "user", "content": prompt}])
    return {"text": reply.text, "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens}
