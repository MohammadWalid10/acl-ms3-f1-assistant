"""Tests for the LLM comparison scripts (eval/llm_eval.py, llm_report.py, llm_qual_sheet.py) with a fake model,
and for Member 3's evaluation files (the answer key and the gold entities)."""
import csv
import json
import os

from eval import llm_eval, llm_qual_sheet, llm_report
from llm.metrics import atoms, correctness
from llm.providers import FakeProvider
from shared.config import REPO_ROOT


def gold_items():
    return llm_eval.read_json(llm_eval.GOLD_PATH)


def test_answer_key_values_are_in_the_gold_rows():
    key = llm_eval.read_json(llm_eval.KEY_PATH)
    by_id = {item["id"]: item for item in gold_items()}
    answerable = {i for i, item in by_id.items() if item.get("rows")}
    assert set(key) - {"_about"} == answerable
    for item_id in answerable:
        row_text = " ; ".join(map(str, atoms(by_id[item_id]["rows"])))
        # every expected value, said plainly, is found in the rows read out
        assert correctness(row_text, key[item_id])["score"] == 1.0, item_id


def test_gold_entities_match_the_gold_parameters():
    entities = llm_eval.read_json(llm_eval.ENTITIES_PATH)
    for item in gold_items():
        if not item.get("params"):
            continue
        params, found = item["params"], entities[item["id"]]
        drivers = [d["id"] for d in found.get("drivers", [])]
        assert drivers == [params[k] for k in ("driver_id", "driver_2_id") if params.get(k) is not None]
        for slot in ["constructor", "circuit", "race"]:
            assert found.get(slot, {}).get("id") == params.get(slot + "_id"), item["id"]
            assert slot not in found or found[slot]["name"] != ""


def run_fake(tmp_path, *extra):
    return llm_eval.main(["--fake", "--out", str(tmp_path), "--models", "gpt-oss-20b,qwen3.8-27b", *extra])


def test_fake_run_is_cached_and_reported(tmp_path, capsys):
    assert run_fake(tmp_path, "--only", "drv-1,race-2,oos-1,emp-1,amb-1,case-1") == 0
    path = tmp_path / llm_eval.RESULTS_FILE
    lines = path.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    # 2 models: drv-1, race-2, oos-1 and emp-1 in 2 styles x 2 versions, oos-1 again with no rows, 1 explanation
    assert len(records) == 2 * (4 * 4 + 4 + 1)
    assert not any(r["item_id"] == "amb-1" for r in records)  # ambiguous: the app asks which driver
    outcomes = {(r["item_id"], r["task"]): r["outcome"] for r in records}
    assert outcomes[("oos-1", "qa")] == "refusal"
    assert outcomes[("oos-1", "oos")] == "llm"
    assert outcomes[("emp-1", "qa")] == "no_data"
    assert outcomes[("drv-1", "qa")] == "llm"
    drv = next(r for r in records if r["item_id"] == "drv-1")
    assert drv["expected"] == [11]
    assert drv["ctx"]["entities"]["drivers"][0]["name"] == "Charles Leclerc"

    assert run_fake(tmp_path, "--only", "drv-1,race-2,oos-1,emp-1,amb-1,case-1") == 0  # all cached
    assert len(path.read_text(encoding="utf-8").splitlines()) == len(lines)

    assert llm_report.main(["--results", str(tmp_path)]) == 0
    report = (tmp_path / "llm_report.md").read_text(encoding="utf-8")
    for heading in ["## Question answering, all runs", "## Out-of-scope refusal", "## Zero-shot vs few-shot",
                    "## Before (v1) and after (v2)", "## Podium explanations", "## Failures by stage"]:
        assert heading in report
    with open(tmp_path / "llm_scored_qa.csv", encoding="utf-8") as f:
        scored = list(csv.DictReader(f))
    assert {row["item_id"] for row in scored} == {"drv-1", "race-2", "oos-1", "emp-1"}

    assert llm_qual_sheet.main(["--results", str(tmp_path)]) == 0
    with open(tmp_path / "llm_qualitative_sheet.csv", encoding="utf-8-sig") as f:
        sheet = list(csv.reader(f))
    assert "rater1_fluency_1to5" in sheet[0]
    assert {row[2] for row in sheet[1:]} == {"drv-1", "race-2", "oos-1", "case-1"}


def test_run_stops_after_repeated_api_errors(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(llm_eval, "FakeProvider", lambda reply: FakeProvider(fail="quota"))
    assert run_fake(tmp_path, "--task", "qa") == 2
    records = [json.loads(line) for line in (tmp_path / llm_eval.RESULTS_FILE).read_text(encoding="utf-8").splitlines()]
    assert sum(1 for r in records if r.get("error")) == llm_eval.MAX_ERRORS_IN_A_ROW


def test_qualitative_sheet_takes_the_reports_40_items():
    items = llm_qual_sheet.chosen_items(gold_items())
    assert len(items) == 40
    assert [i["id"] for i in items[-4:]] == ["oos-1", "oos-2", "oos-3", "oos-4"]
    assert "fol-1" not in [i["id"] for i in items] and "qual-5" not in [i["id"] for i in items]
    assert os.path.exists(os.path.join(REPO_ROOT, "eval", "qa_test_set.csv"))


def test_pipeline_runs_rows_for_the_error_analysis():
    """eval/llm_qa_runs.py with fake stages: the follow-up takes the driver from the cache, an out-of-scope
    turn keeps it, and an ambiguous name is asked about instead of answered."""
    from eval import llm_qa_runs
    items = [{"id": "fol-1", "question": "How many points did Lando Norris score in 2021?"},
             {"id": "fol-2", "question": "And in 2022?"},
             {"id": "fol-4", "question": "What is the capital of France?"},
             {"id": "amb-2", "question": "How many podiums did Schumacher get?"}]
    intents = {"fol-1": "driver_performance", "fol-2": "none", "fol-4": "out_of_scope", "amb-2": "driver_performance"}
    by_question = {item["question"]: intents[item["id"]] for item in items}
    named = {"fol-1": {"drivers": [{"id": 846, "name": "Lando Norris"}], "season": 2021},
             "fol-2": {"season": 2022}, "amb-2": {"ambiguous": [{"text": "Schumacher", "candidates": []}]}}
    by_text = {item["question"]: named.get(item["id"], {}) for item in items}
    rows_by_year = {2021: 160.0, 2022: 116.0}
    retrieved = []

    def retrieve(intent, entities):
        retrieved.append(entities)
        return {"template": "driver_record", "cypher": "MATCH", "params": {}, "scope": "GP results",
                "rows": [{"driver": "Lando Norris", "points": rows_by_year[entities["season"]]}], "missing": None}

    fake = FakeProvider(lambda messages, spec: "Lando Norris scored "
                        + ("160.0" if "2021" in messages[-1]["content"].split("### Context")[1] else "116.0")
                        + " points.")
    rows = llm_qa_runs.run_pipeline(items, ["gpt-oss-20b"], lambda q: {"intent": by_question[q]},
                                    lambda q, intent: dict(by_text[q]), retrieve,
                                    {"fol-1": [160.0], "fol-2": [116.0]}, provider=fake)
    by_id = {row["id"]: row for row in rows}
    assert by_id["fol-2"]["intent"] == "driver_performance"
    assert by_id["fol-2"]["driver_ids"] == "846" and by_id["fol-2"]["season"] == 2022
    assert (by_id["fol-2"]["correct"], by_id["fol-2"]["faithful"]) == ("1", "1")
    assert by_id["fol-4"]["template"] == "" and by_id["fol-4"]["correct"] == ""
    assert by_id["amb-2"]["asked_clarification"] == "1" and by_id["amb-2"]["answer"] == ""
    assert len(retrieved) == 2


def test_pipeline_does_not_carry_slots_into_a_new_question():
    """A complete new question must not inherit the previous question's driver and circuit: drv-4 then con-1
    of the QA set (ids as written in eval/qa_test_set.csv). The run goes through the app's session rules."""
    from eval import llm_qa_runs
    drv_4 = "How many wins did Lewis Hamilton have at Silverstone before 2020?"
    con_1 = "How reliable was Williams between 2014 and 2021?"
    items = [{"id": "drv-4", "question": drv_4}, {"id": "con-1", "question": con_1}]
    intents = {drv_4: "driver_performance", con_1: "constructor_performance"}
    named = {drv_4: {"drivers": [{"id": 1, "name": "Lewis Hamilton"}], "circuit": {"id": 9, "name": "Silverstone"},
                     "year_to": 2019, "missing": [], "ambiguous": []},
             con_1: {"constructor": {"id": 3, "name": "Williams"}, "year_from": 2014, "year_to": 2021,
                     "missing": [], "ambiguous": []}}

    def retrieve(intent, entities):
        return {"template": "t", "cypher": "MATCH", "params": {}, "scope": "", "rows": [{"value": 1}],
                "missing": None}

    rows = llm_qa_runs.run_pipeline(items, ["gpt-oss-20b"], lambda q: {"intent": intents[q], "method": "llm"},
                                    lambda q, intent: dict(named[q]), retrieve, {}, provider=FakeProvider("A."))
    by_id = {row["id"]: row for row in rows}
    assert by_id["con-1"]["constructor_id"] == "3"
    assert by_id["con-1"]["driver_ids"] == "" and by_id["con-1"]["circuit_id"] == ""
    assert by_id["con-1"]["intent_method"] == "llm" and by_id["con-1"]["outcome"] == "llm"


def test_a_year_span_from_the_rows_is_a_derived_figure():
    ctx = {"params": {}, "rows": [{"shared_races": 100, "first_year": 2017, "last_year": 2021}]}
    assert 5.0 in llm_report.derivable_numbers(ctx)
