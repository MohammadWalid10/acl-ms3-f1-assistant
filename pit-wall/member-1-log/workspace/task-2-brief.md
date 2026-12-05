### Task 2: Name tables and `normalise`

**Files:**
- Create: `nlu/names.py`
- Test: `tests/test_nlu_names.py`

**Interfaces:**
- Consumes: `retrieval.retrieve.run_query(cypher, params) -> list[dict]`.
- Produces:
  - `normalise(text: str) -> str`.
  - `load_tables(run=run_query) -> dict` with keys `drivers` (`{"id","name","forename","surname","first","last"}`, years from Results), `constructors` (`{"id","name","ref"}`), `circuits` (`{"id","name","city","country","ref"}`), `races` (`{"id","name","year","circuit_id"}`).
  - `get_tables() -> dict`: loads once into module variable `TABLES`, then reuses it.
  - `TEAM_ALIASES`, `CIRCUIT_ALIASES`, `DRIVER_ALIASES`: dicts normalised alias → id.

Aliases to include (each id checked in the graph by a live test): teams — "redbull", "red bull racing" → 9; "mercedes amg", "merc", "amg" → 131; "scuderia ferrari" → 6; "alpine" → 214; "haas" → 210; "racing bulls", "visa cash app rb" → 215; "kick sauber" → 15. Circuits — "spa", "spa francorchamps" → 13; "interlagos" → 18; "cota" → 69; "yas marina" → 24; "losail" → 78; "monaco", "monte carlo" → 6; "barcelona", "catalunya" → 4 (city "Barcelona" otherwise matches two old circuits). Drivers — "checo" → Pérez's id (look it up).

- [ ] **Step 1: Write the failing tests** (fake `run` returning a tiny table, no Neo4j): `test_normalise`: `normalise("Pérez's") == "perez s"`, `normalise("  São-Paulo!! ") == "sao paulo"`, `normalise("NÜRBURGRING") == "nurburgring"`; `test_load_tables_shapes` (fake run → four lists with the keys above); `test_get_tables_loads_once` (a counting fake run is called 4 times across two `get_tables` calls). Live (skip if Neo4j down): `test_tables_counts` → 861 drivers, 212 constructors, 77 circuits, 1,125 races; `test_alias_ids_exist` → every alias id is in its table.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_nlu_names.py -q` → FAIL.
- [ ] **Step 3: Implement** (use the **neo4j-cypher-skill** for the queries). Four read-only Cypher queries with named columns and an aggregation or `LIMIT`; `get_tables(run=run_query)` accepts the fake for tests.
- [ ] **Step 4: Run** → PASS (live tests pass, not skipped, on this machine).
- [ ] **Step 5:** Ask before committing; commit `nlu/names.py tests/test_nlu_names.py`.

