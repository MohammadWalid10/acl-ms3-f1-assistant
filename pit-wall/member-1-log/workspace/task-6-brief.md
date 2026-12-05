### Task 6: LLM classifier and `classify`

**Prerequisite:** the user provides the Groq key; it goes into `config.txt` (never printed, never committed).

**Files:**
- Create: `nlu/llm_classifier.py`, `nlu/classify.py`
- Test: `tests/test_nlu_llm_classifier.py`

**Interfaces:**
- Consumes: `langchain_groq.ChatGroq` (check current usage with **context7** first); `shared.config.load_config`, `has_groq_key`; `classify_rules`; `INTENTS`.
- Produces:
  - `call_groq(prompt: str, model: str) -> {"text","input_tokens","output_tokens"}`: `ChatGroq(model, api_key, temperature=0, reasoning_effort="low", timeout=20, max_retries=1)`; raises on any failure, including a missing key.
  - `build_prompt(message: str) -> str`: each label with its description and 2–3 of its examples, plus `none` and `unsure` with one line each, then the message, ending "Answer with exactly one label from this list and nothing else."
  - `parse_label(text: str) -> str`: strip spaces, quotes, backticks and a final full stop, lower-case; not one of the 11 labels or `none`/`unsure` → `unsure`.
  - `classify_llm(message, call=call_groq, model="openai/gpt-oss-20b") -> {"intent","method":"llm","raw": <model text>,"input_tokens","output_tokens","latency_s"}`; on any exception → `classify_rules(message)` with `method "rules_fallback"` and `raw` = the error class name.
  - `nlu/classify.py`: `DEPLOYED = "llm"` (set from Task 8's numbers) and `classify(message) -> dict` that calls the deployed classifier. Member 4 calls only this and `extract_entities`.

- [ ] **Step 1: Write the failing tests** with fake `call` functions: `test_parse_label` (`" 'Race_Result'. "` → `race_result`; `"I think race_result"` → `unsure`; `"none"` → `none`); `test_prompt_lists_every_label`; `test_off_list_reply_is_unsure`; `test_failure_falls_back_to_rules` (fake raises → `method "rules_fallback"`, intent equals `classify_rules`'s); `test_classify_uses_deployed`. Live (skip without key): the brief's five example questions → print the labels.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS; show the live labels to the user.
- [ ] **Step 5:** Ask before committing.

