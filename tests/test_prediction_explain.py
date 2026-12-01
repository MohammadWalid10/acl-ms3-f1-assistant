"""The podium explanation (brief 4.c): the prompt's three parts, the fallback, and pre-race graph facts.

The LLM is replaced by a fake call, so these tests make no API request. The graph-fact tests need Neo4j
and skip when it is not reachable.
"""
import pandas as pd
import pytest

from ms1_export.check_bundle import TABLE_PATH
from prediction import explain as explain_module
from prediction.explain import API_ERROR, TASK, build_prompt, explain, fallback_explanation, prerace_facts
from prediction.predict import explain_local, prefill
from retrieval.retrieve import is_reachable
from retrieval.templates import FACT_TEMPLATES

CAUSAL_WORDS = ["because", "cause", "due to", "led to", "leads to", "results in", "thanks to"]  # "cause" also catches "caused"
TABLE = pd.read_csv(TABLE_PATH)


@pytest.fixture(scope="module")
def norris():
    """Lando Norris (846) at the 2024 Abu Dhabi Grand Prix (1144): values and their local explanation."""
    row = prefill(846, 1144)
    return {"values": row["values"], "local": explain_local(row["values"]), "constructor_id": row["constructor_id"]}


SAMPLE_FACTS = [{"template": "driver_circuit_before", "scope": "The driver's starts at this circuit before this race.",
                 "rows": [{"driver": "Lando Norris", "circuit": "Yas Marina Circuit", "earlier_starts_here": 5,
                           "earlier_podiums_here": 0}]},
                {"template": "team_season_before", "scope": "The team's entries earlier this season.", "rows": []}]


def test_prompt_has_three_parts_in_order(norris):
    prompt = build_prompt(norris["values"], norris["local"], SAMPLE_FACTS, "Lando Norris", "2024 Abu Dhabi Grand Prix")
    persona = prompt.index("PERSONA")
    context = prompt.index("CONTEXT")
    task = prompt.index("TASK")
    assert persona < context < task
    assert "Lando Norris" in prompt and "2024 Abu Dhabi Grand Prix" in prompt
    assert "69.1%" in prompt                                   # the probability
    assert "Yas Marina Circuit" in prompt and "earlier_starts_here: 5" in prompt
    assert "no earlier data" in prompt                          # an empty fact is said, not hidden


def test_defaults_are_marked_as_not_known(norris):
    """A median default must not be presented as a fact about the driver (brief 4.c: invent no value)."""
    source = {}
    for feature in norris["values"]:
        source[feature] = "table"
    source["career_starts"] = "median"
    source["grid_pos"] = "user"
    prompt = build_prompt(norris["values"], norris["local"], [], None, None, source)
    career_line = [line for line in prompt.splitlines() if line.startswith("- Career starts =")][0]
    grid_line = [line for line in prompt.splitlines() if line.startswith("- Grid position =")][0]
    assert "default" in career_line and "not known for this driver" in career_line
    assert "given by the user" in grid_line
    assert "not known for this driver" in TASK


def test_prompt_names_up_and_down_pushes_with_their_size(norris):
    prompt = build_prompt(norris["values"], norris["local"], [], None, None)
    up = [item for item in norris["local"]["contributions"] if item["shap"] > 0][0]
    down = [item for item in norris["local"]["contributions"] if item["shap"] < 0][0]
    assert up["label"] in prompt
    assert down["label"] in prompt
    assert f"{100 * up['without_probability']:.1f}%" in prompt  # "roughly how much": the probability without it


def test_features_are_named_by_their_labels(norris):
    prompt = build_prompt(norris["values"], norris["local"], [], None, None)
    for item in norris["local"]["contributions"]:
        assert item["label"] in prompt
        assert item["feature"] + " " not in prompt              # no raw column names such as "grid_pos"


def test_prompt_includes_ms1_global_findings(norris):
    prompt = build_prompt(norris["values"], norris["local"], [], None, None)
    assert "Grid position (0.68)" in prompt                     # the top global mean |SHAP| from the bundle


def test_task_forbids_causal_wording():
    assert "not a cause" in TASK
    assert "relies on" in TASK


def test_fake_llm_reply_is_used(norris):
    def fake_call(prompt, model):
        return {"text": "The model relies most on the grid position.", "input_tokens": 900, "output_tokens": 60}
    result = explain(norris["values"], norris["local"], [], model="test-model", call=fake_call)
    assert result["text"] == "The model relies most on the grid position."
    assert result["error"] is None
    assert result["model"] == "test-model"
    assert (result["input_tokens"], result["output_tokens"]) == (900, 60)
    assert "PERSONA" in result["prompt"]
    assert result["latency_s"] >= 0


def test_api_failure_falls_back(norris):
    def broken_call(prompt, model):
        raise ConnectionError("no route to host")
    result = explain(norris["values"], norris["local"], [], call=broken_call)
    assert result["error"] == API_ERROR == "API connection error"
    assert result["text"] == fallback_explanation(norris["local"])
    assert result["input_tokens"] is None


def test_failure_detail_is_kept_for_the_log(norris):
    """The user sees only "API connection error"; the turn log keeps what actually failed."""
    def limited_call(prompt, model):
        raise RuntimeError("Error code: 429 - rate limit reached")
    result = explain(norris["values"], norris["local"], [], call=limited_call)
    assert result["error"] == API_ERROR
    assert result["error_detail"] == "RuntimeError: Error code: 429 - rate limit reached"

    def working_call(prompt, model):
        return {"text": "fine", "input_tokens": 1, "output_tokens": 1}
    assert explain(norris["values"], norris["local"], [], call=working_call)["error_detail"] is None


def test_empty_reply_falls_back(norris):
    def empty_call(prompt, model):
        return {"text": "   ", "input_tokens": 900, "output_tokens": 500}   # a reasoning model that ran out of tokens
    result = explain(norris["values"], norris["local"], [], call=empty_call)
    assert result["error"] == API_ERROR
    assert result["text"] == fallback_explanation(norris["local"])


def test_missing_key_is_an_api_error(norris, monkeypatch):
    monkeypatch.setattr(explain_module, "load_config", lambda: {})
    result = explain(norris["values"], norris["local"], [])
    assert result["error"] == API_ERROR


def test_fallback_reads_the_numbers_without_causal_words(norris):
    text = fallback_explanation(norris["local"])
    assert "69.1%" in text
    top = norris["local"]["contributions"][0]
    assert top["label"] in text
    for word in CAUSAL_WORDS:
        assert word not in text.lower(), f"fallback uses causal wording: '{word}'"


# ---------------------------------------------------------------- pre-race graph facts (live, Neo4j)
live = pytest.mark.skipif(not is_reachable(), reason="Neo4j is not reachable with config.txt")


def facts_by_name(facts):
    by_name = {}
    for fact in facts:
        by_name[fact["template"]] = fact
    return by_name


@live
def test_every_fact_runs_with_a_trace():
    facts = facts_by_name(prerace_facts(846, 1144, 1))
    assert sorted(facts) == sorted(FACT_TEMPLATES)
    for fact in facts.values():
        assert fact["params"]["race_id"] == 1144
        assert fact["cypher"] != "" and fact["scope"] != ""


@live
def test_season_facts_count_only_earlier_races():
    facts = facts_by_name(prerace_facts(846, 1144, 1))
    abu_dhabi_round = int(TABLE[TABLE.raceId == 1144]["round"].iloc[0])
    # every earlier 2024 race, and not this one
    assert facts["driver_season_before"]["rows"][0]["earlier_starts_this_season"] == abu_dhabi_round - 1
    assert facts["team_season_before"]["rows"][0]["earlier_races_this_season"] == abu_dhabi_round - 1


@live
def test_first_race_of_a_season_has_no_season_facts():
    opener = TABLE[(TABLE.year == 2024) & (TABLE["round"] == 1) & (TABLE.driverId == 846)].iloc[0]
    facts = facts_by_name(prerace_facts(846, int(opener.raceId), int(opener.constructorId)))
    assert facts["driver_season_before"]["rows"] == []
    assert facts["team_season_before"]["rows"] == []


@live
def test_circuit_fact_matches_ms1_feature_for_every_driver():
    """The graph's podium rate at the circuit before the race equals MS1's leakage-safe circuit_podium_rate.

    Norris won race 1144: if the race leaked into the fact, his rate would not be 0.0 as in the table.
    """
    for race_id in [1144, 1110]:
        for _, row in TABLE[TABLE.raceId == race_id].iterrows():
            fact = facts_by_name(prerace_facts(int(row.driverId), race_id, None))["driver_circuit_before"]
            if pd.isna(row.circuit_podium_rate):
                assert fact["rows"] == [], f"driver {row.driverId}: first visit, but the graph found earlier races"
            else:
                assert fact["rows"][0]["podium_rate_here"] == round(row.circuit_podium_rate, 3), \
                    f"driver {row.driverId} in race {race_id}"


@live
def test_no_constructor_means_no_team_fact():
    facts = facts_by_name(prerace_facts(846, 1144, None))
    assert "team_season_before" not in facts
    assert "driver_circuit_before" in facts
