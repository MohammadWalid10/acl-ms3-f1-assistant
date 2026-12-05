### Task 3: Years and ranges

**Files:**
- Create: `nlu/entities.py` (first part)
- Test: `tests/test_nlu_entities.py`

**Interfaces:**
- Produces: `extract_years(text: str) -> dict` with any of `season`, `year_from`, `year_to` (ints), and `consumed` (list of the matched year strings, so a race's year is not read twice).

Rules (first matching rule wins; years are `19xx`/`20xx` 4-digit tokens):
| Text | Result |
|---|---|
| "between 2014 and 2021", "from 2014 to 2021", "2014-2021", "2014–2021", "2014 to 2021" | `year_from 2014, year_to 2021` |
| "before 2020" | `year_to 2019` |
| "until/up to/through 2020" | `year_to 2020` |
| "since 2016", "from 2016" (no "to") | `year_from 2016` |
| "after 2015" | `year_from 2016` |
| two separate years ("in 2020 and 2021") | `year_from` = smaller, `year_to` = larger |
| one year | `season` |

- [ ] **Step 1: Write the failing tests**, one per row, plus `test_no_year` → no year keys, `test_follow_up_year_only`: `extract_years("2021?")` → `season 2021`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** with one regex per row, in the table's order.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5:** Ask before committing.

