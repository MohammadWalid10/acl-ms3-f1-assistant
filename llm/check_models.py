"""check_models.py - ping every configured model with one tiny request and report which ones answer.

    python -m llm.check_models            # all models
    python -m llm.check_models qwen3.8-27b  # one model (run from the repo root, in the .venv)

Free-tier model names change; use this before an evaluation run. Prints no keys.
"""
import sys
import time

from llm.config import MODELS, has_key
from llm.providers import OpenAICompatProvider, ProviderError


def main(argv=None) -> int:
    models = {spec.alias: spec for spec in MODELS}
    names = (argv if argv is not None else sys.argv[1:]) or list(models)
    provider = OpenAICompatProvider(max_retries=0, timeout=20)
    failures = 0
    for name in names:
        spec = models[name]
        if not has_key(spec):
            print(f"{name:20s} {spec.model_id:50s} SKIP  ({spec.key_name} not set in config.txt)")
            continue
        start = time.perf_counter()
        try:
            r = provider.chat(spec, [{"role": "user", "content": "Reply with the single word: ready"}])
            print(f"{name:20s} {spec.model_id:50s} OK    {time.perf_counter() - start:5.2f}s  "
                  f"in={r.input_tokens} out={r.output_tokens}  {r.text[:40]!r}")
        except ProviderError as exc:
            failures += 1
            print(f"{name:20s} {spec.model_id:50s} FAIL  {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
