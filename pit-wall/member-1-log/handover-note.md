# Member 1 hand-over note (for Members 2 and 4)

1. **Labels:** exactly Member 2's 11 (`nlu/intents.py` `LABELS`), plus two non-labels: `none` = the message names no new intent (a follow-up such as "And in 2020?": keep the cached intent), `unsure` = ask the user to rephrase.
2. **Classify (Member 4 calls this):** `from nlu.classify import classify` → `classify("Who won the 2019 German Grand Prix?")` → `{"intent": "race_result", "method": "llm", "raw": "race_result", ...}`. `method` is `"rules"`, `"llm"` or `"rules_fallback"` (Groq failed or no key: the rule classifier answered).
3. **Entities (Member 4 calls this, Member 2's `retrieve` reads it):** `from nlu.entities import extract_entities` → `extract_entities("How many wins did Hamilton have at Silverstone before 2020?", "driver_performance")` →
   `{"circuit": {"id": 9, "name": "Silverstone Circuit"}, "year_to": 2019, "missing": [], "ambiguous": [{"text": "Hamilton", "candidates": [{"id": 1, "name": "Lewis Hamilton", "years": "2007-2024"}, {"id": 708, "name": "Duncan Hamilton", "years": "1951-1953"}]}]}`
4. **Keys** (Member 2's): `drivers` (list of `{"id","name"}`, two for head-to-head), `constructor`, `circuit` (`{"id","name"}`), `race` (`{"id","name","year"}`), `season`, `year_from`, `year_to`. **Only the keys the message names are present**, so the cache replaces only those. `missing` and `ambiguous` are always present.
5. **A pronoun fills nothing:** for "he", "his" or "they", take the value from the cache.
6. **`missing`** (Member 4 asks for it): e.g. `["race"]`, `["second driver"]`, `["race or driver"]`. **`ambiguous`** (Member 4 asks the user to pick a candidate's id).
7. **A circuit plus one year** becomes `race` when the intent needs a race (also for `podium_prediction`, so `prefill(driver_id, race_id, given)` gets a race id). Two races that year (Red Bull Ring 2020) → `ambiguous` with both.
8. **Member 2:** please confirm these keys still match `retrieve.to_params`.
