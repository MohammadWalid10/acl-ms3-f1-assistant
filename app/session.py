"""session.py - one conversation's state: the entity cache, follow-ups and clarification turns (brief 1.a, 1.b).

The state is one plain dict per browser session:
    state = new_session()
    state == {"intent": None,      # the last in-domain intent, kept for a follow-up that names no new one
              "entities": {},      # the entity cache: the last identified drivers, team, circuit, race, years
              "pending": None,     # a clarifying question waiting for its answer (one message long):
                                   # {"question", "items" (the names still to pick), "drivers" (named by it)}
              "history": [],       # the turns, for the chat view
              "turns": 0}

Example (the brief's follow-ups, real values from the graph):
    "How many points did Lewis Hamilton score in 2018?" -> cache {"drivers": [Lewis Hamilton 1], "season": 2018}
    "And in 2020?"        -> the message names only a season: the cache keeps the driver, the season becomes 2020
    "What about Norris?"  -> the driver becomes Lando Norris (846), the season stays 2020
"""
import re

from neo4j.exceptions import DriverError, Neo4jError

from llm.answer import clarify_text, compare_models
from llm.contract import (INTENT_OUT_OF_SCOPE, INTENT_PODIUM_PREDICTION, NO_DATA_TEXT, PREDICTION_ROUTE_TEXT,
                          REFUSAL_TEXT, build_ctx)
from nlu.classify import classify
from nlu.entities import circuit_to_race, extract_entities, needs_of, still_missing, words_without_names
from nlu.names import get_tables, normalise
from nlu.rule_classifier import FOLLOW_UP_CUE, PRONOUNS
from prediction.given import read_given
from retrieval.retrieve import retrieve
from retrieval.templates import INTENT_TEMPLATES, TEMPLATES

# The entity slots the cache keeps (Member 2's keys). "missing", "ambiguous" and "no_race" describe one
# message only, so they are never cached.
SLOTS = ["drivers", "constructor", "circuit", "race", "season", "year_from", "year_to"]
# A season and a range are one slot: a message that names any of them replaces all three.
YEAR_SLOTS = ["season", "year_from", "year_to"]

REPHRASE_TEXT = "I could not tell what you are asking. Could you rephrase the question?"
DB_DOWN_TEXT = ("The knowledge graph (Neo4j) cannot be reached, so I cannot answer now. Start the database "
                "and ask again.")

# The words used to ask for a missing entity (the slot names come from nlu.entities.still_missing).
SLOT_WORDS = {"driver": "a driver", "second driver": "a second driver", "team": "a team", "circuit": "a circuit",
              "race": "a race (Grand Prix and year)", "season": "a season or a range of years"}
# Words that point back to the race or the years of the conversation ("How many points did Hamilton score there?").
# "there" counts only as a place, never in "were there", "is there" or "there are".
PLACE_REFERENCES = re.compile(r"\b((?<!is )(?<!are )(?<!was )(?<!were )(?<!be )(?<!been )"
                              r"there(?! (is|are|was|were|s|have|has|had)\b)"
                              r"|that (race|grand prix|gp|year|season|weekend)|the same (race|year|season))\b")
# The Cypher parameter each cached slot becomes (Member 2's to_params).
SLOT_PARAMETERS = {"drivers": "driver_id", "constructor": "constructor_id", "circuit": "circuit_id"}
# Replies that accept the only candidate of "Did you mean Jackie Lewis?".
YES_WORDS = ["yes", "y", "yeah", "yep", "correct", "right", "yes please"]


def new_session():
    """The state of a new conversation: nothing cached yet."""
    return {"intent": None, "entities": {}, "pending": None, "history": [], "turns": 0}


def is_follow_up(intent_label, named, message):
    """True when the message builds on the conversation instead of standing on its own.

    It does when the classifier found no new question type ("And in 2020?" -> "none"), when it opens like a
    follow-up ("What about Norris's points?", "And how many podiums?"), when it points back to the race or the
    years ("How many points did Hamilton score there?"), or when it leaves an entity missing AND uses a pronoun
    ("How many points did he score in 2019?": "he" names nobody). A missing entity alone is not enough: "How
    many points did Verstapen score in 2021?" (misspelt) names no driver we know, and the cached driver must not
    answer for him, so the driver is asked for instead.
    """
    if intent_label == "none":
        return True
    text = normalise(message)
    # The rule classifier's patterns (Member 1): and/what about/how about/..., he/him/his/she/her/they/...
    if FOLLOW_UP_CUE.search(text) is not None or PLACE_REFERENCES.search(text) is not None:
        return True
    if len(named.get("missing", [])) == 0:
        return False
    return PRONOUNS.search(text) is not None


def needs_race(intent):
    """True when one of the intent's alternatives needs a race (race_result, qualifying_grid, ...)."""
    for alternative in needs_of(intent):  # Member 1's list of the intent's needed entities
        if "race" in alternative:
            return True
    return False


def takes_driver_or_team(intent):
    """True when the intent asks about a team or about something else, one at a time: retirements (a driver or a
    team), pit stops (a race, where a driver or a team narrows the rows, or a team over years)."""
    alternatives = needs_of(intent)
    return ["team"] in alternatives and len(alternatives) > 1


def uses(intent, slot):
    """True when one of the intent's templates takes the slot. A circuit also counts for an intent that needs a
    race: the circuit and a year make the race."""
    if slot == "circuit" and needs_race(intent):
        return True
    for name in INTENT_TEMPLATES[intent]:
        template = TEMPLATES[name]  # Member 2's templates: the parameters each one needs or may take
        if SLOT_PARAMETERS[slot] in template["needs"] + template["optional"]:
            return True
    return False


def follow_up_intent(intent, named):
    """The intent for a follow-up that names no new question type: the cached one, unless the message names only
    something that intent cannot use.
    - a team alone goes to constructor_performance ("What about Ferrari?" after a Leclerc question);
    - a driver alone goes to driver_performance ("What about Hamilton?" after a race result);
    - a circuit or a race the intent cannot use gives None, and the app asks to rephrase instead of answering
      without it ("And at Monza?" after a team's retirements over several years).
    The prediction intent is kept: it is not a retrieval template."""
    if intent not in INTENT_TEMPLATES:
        return intent
    if "constructor" in named and "drivers" not in named and not uses(intent, "constructor"):
        return "constructor_performance"
    if "drivers" in named and "constructor" not in named and not uses(intent, "drivers"):
        return "driver_performance"
    if ("circuit" in named or "race" in named) and not uses(intent, "circuit"):
        return None
    return intent


def circuit_of_race(race_id, tables):
    """The circuit {"id", "name"} a race was held at, from the name tables."""
    for race in tables["races"]:
        if race["id"] == race_id:
            for circuit in tables["circuits"]:
                if circuit["id"] == race["circuit_id"]:
                    return {"id": circuit["id"], "name": circuit["name"]}
    return None


def race_as_circuit_and_year(named, intent, tables=None):
    """The message's entities with a named race turned into its circuit and its season, for an intent that
    needs no race: driver_record, constructor_record and the other templates of such intents take a circuit
    and years, never a race id ("Lewis Hamilton at the 2019 German Grand Prix" -> Hockenheim, 2019).
    Unchanged for an intent that needs a race, or when no race is named."""
    if "race" not in named or needs_race(intent):
        return named
    if tables is None:
        tables = get_tables()
    changed = dict(named)
    race = changed.pop("race")
    changed["circuit"] = circuit_of_race(race["id"], tables)
    changed["season"] = race["year"]
    return changed


def merge_entities(cache, named, intent, tables=None):
    """The cache with the slots this message names put in. Returns (entities, ambiguous).

    - a slot the message names replaces the cached one; the others stay;
    - the years are one slot ("before 2020" then "And in 2014?" keeps no year_to);
    - a race the message names fixes the circuit and the year, so the cached circuit and years go;
    - for an intent that takes a driver or a team (retirements, pit stops), they are one slot: "What about
      Ferrari?" after a Leclerc question drops Leclerc (the driver template would otherwise run first);
    - a cached race goes with its circuit and year: when the message changes either, or the intent takes no
      race, the race is split into its circuit and year, so "And in 2018?" after "the 2019 German Grand Prix"
      looks for the 2018 race there, and "How many points did Hamilton score there?" looks at 2019 there;
    - for an intent that needs a race, a circuit plus one season becomes that race (Member 1's
      circuit_to_race): two races that year come back in `ambiguous`, none gives "no_race";
    - a head-to-head follow-up that names one driver keeps the cached other driver ("How did he do against
      Bottas?").
    `ambiguous` items are {"slot", "text", "candidates"}. The name tables are read only when a race or a
    circuit is involved.
    """
    entities = {}
    for slot in SLOTS:
        if slot in cache:
            entities[slot] = cache[slot]

    if "race" in named:
        for slot in ["circuit"] + YEAR_SLOTS:
            entities.pop(slot, None)

    if takes_driver_or_team(intent):
        if "drivers" in named:
            entities.pop("constructor", None)
        if "constructor" in named:
            entities.pop("drivers", None)

    names_years = False
    for slot in YEAR_SLOTS:
        if slot in named:
            names_years = True
    if names_years:
        for slot in YEAR_SLOTS:
            entities.pop(slot, None)

    changes_race = names_years or "circuit" in named or not needs_race(intent)
    if "race" in entities and "race" not in named and changes_race:
        if tables is None:
            tables = get_tables()
        race = entities.pop("race")
        entities["circuit"] = circuit_of_race(race["id"], tables)
        if not names_years:
            entities["season"] = race["year"]

    for slot in SLOTS:
        if slot in named:
            entities[slot] = named[slot]

    named_drivers = named.get("drivers", [])
    if intent == "head_to_head" and len(named_drivers) == 1:
        others = [driver for driver in cache.get("drivers", []) if driver["id"] != named_drivers[0]["id"]]
        if len(others) > 0:
            entities["drivers"] = [others[0], named_drivers[0]]

    ambiguous = []
    if needs_race(intent) and "circuit" in entities and "season" in entities and "race" not in entities:
        if tables is None:
            tables = get_tables()
        pairs = []  # circuit_to_race adds (slot, item) pairs, and sets "race" or "no_race" itself
        circuit_to_race(entities, pairs, tables)
        for slot, item in pairs:
            ambiguous.append({"slot": slot, "text": item["text"], "candidates": item["candidates"]})
    return entities, ambiguous


def slot_text(slot, value):
    """One cached value as the sidebar shows it: the name, then the graph id in brackets."""
    if slot == "drivers":
        return ", ".join(driver["name"] + " (" + str(driver["id"]) + ")" for driver in value)
    if slot == "race":
        return str(value["year"]) + " " + value["name"] + " (" + str(value["id"]) + ")"
    if slot in ["constructor", "circuit"]:
        return value["name"] + " (" + str(value["id"]) + ")"
    return str(value)


def cache_rows(state):
    """The entity cache as table rows for the interface (brief 1.b: "Show the cache in the interface")."""
    rows = [{"slot": "intent", "value": state["intent"] or "(none yet)"}]
    for slot in SLOTS:
        if slot in state["entities"]:
            rows.append({"slot": slot, "value": slot_text(slot, state["entities"][slot])})
    return rows


# ---------------------------------------------------------------- clarifying questions

def no_race_text(name):
    return 'The knowledge graph has no race for "' + name + '": it was not held, or it is outside 1950-2024.'


def missing_text(missing):
    """The question for missing entities: ["race or driver"] -> "... a race (Grand Prix and year) or a driver ..."."""
    parts = []
    for slot in missing:
        words = [SLOT_WORDS.get(choice, "a " + choice) for choice in slot.split(" or ")]
        parts.append(" or ".join(words))
    return clarify_text(" and ".join(parts))


def candidate_text(candidate):
    return candidate["name"] + " (" + candidate["years"] + ")"


def ambiguous_text(item):
    """The question for a name that fits several entities, or one entity from other years (brief 1.b)."""
    candidates = item["candidates"]
    if len(candidates) == 1:
        return "Did you mean " + candidate_text(candidates[0]) + "?"
    listed = ", ".join(candidate_text(candidate) for candidate in candidates)
    return item["text"] + " matches more than one " + item["slot"] + ": " + listed + ". Which one do you mean?"


def slot_of(candidate, tables):
    """Which slot an ambiguous candidate fills. The extractor's "ambiguous" list does not say, so the
    candidate is looked up by its id AND its name (ids repeat across tables: driver 1 is not circuit 1)."""
    for slot, table in [("driver", "drivers"), ("team", "constructors"), ("circuit", "circuits"), ("race", "races")]:
        for row in tables[table]:
            if row["id"] == candidate["id"] and row["name"] == candidate["name"]:
                return slot
    return "driver"


def pick_candidate(reply, candidates):
    """The candidate the reply names, or None. A reply that is a candidate's full name picks it (a button sends
    the full name, and "Las Vegas Street Circuit" is inside "Las Vegas Strip Street Circuit"); otherwise every
    word of the reply must be in exactly one candidate's name ("Michael" -> Michael Schumacher); "yes" accepts
    a single candidate."""
    words = normalise(reply).split()
    if len(candidates) == 1 and normalise(reply) in YES_WORDS:
        return candidates[0]
    if len(words) == 0:
        return None
    for candidate in candidates:
        if normalise(candidate["name"]) == normalise(reply):
            return candidate
    matches = []
    for candidate in candidates:
        name_words = normalise(candidate["name"]).split()
        if all(word in name_words for word in words):
            matches.append(candidate)
    if len(matches) == 1:
        return matches[0]
    return None


def place_in_question(question, text, named_drivers):
    """How many of the named drivers the question names before `text` (the ambiguous name), so a picked driver
    keeps his place: "How did Schumacher do against Hamilton?" -> 0, Schumacher stays the first driver."""
    words = " " + normalise(question) + " "
    at = words.find(" " + normalise(text) + " ")
    before = 0
    for driver in named_drivers:
        places = [words.find(" " + part + " ") for part in normalise(driver["name"]).split()]
        places = [place for place in places if place >= 0]
        if len(places) > 0 and at >= 0 and min(places) < at:
            before += 1
    return before


def entities_of_choice(slot, candidate, named_drivers, place=None):
    """The entities a picked candidate names, in the extractor's shape. A driver joins the drivers the asking
    message itself named (not the cached ones), at `place` (the end when None), so merge_entities treats the
    pick like a typed name: it replaces the cached driver, or joins the cached other driver of a head-to-head."""
    if slot == "driver":
        drivers = list(named_drivers)
        if place is None:
            place = len(drivers)
        drivers.insert(place, {"id": candidate["id"], "name": candidate["name"]})
        return {"drivers": drivers}
    if slot == "race":
        return {"race": {"id": candidate["id"], "name": candidate["name"], "year": int(candidate["years"])}}
    if slot == "team":
        return {"constructor": {"id": candidate["id"], "name": candidate["name"]}}
    return {"circuit": {"id": candidate["id"], "name": candidate["name"]}}


# ---------------------------------------------------------------- one message -> one turn

def new_turn(number, message):
    """An empty turn. "question" is what the language models see (the message, or the clarified question)."""
    return {"id": number, "message": message, "question": message, "kind": "", "intent": None, "method": "",
            "classifier": {}, "entities": {}, "from_cache": [], "from_both": [], "retrieval": None, "ctx": None,
            "text": "",
            "candidates": None, "prediction": None, "answers": []}


def finish(turn, kind, text):
    turn["kind"] = kind
    turn["text"] = text
    return turn


def ambiguous_items(named, tables):
    """The extractor's ambiguous names with the slot each one fills."""
    items = []
    for item in named.get("ambiguous", []):
        slot = "driver"
        if len(item["candidates"]) > 0:
            if tables is None:
                tables = get_tables()
            slot = slot_of(item["candidates"][0], tables)
        items.append({"slot": slot, "text": item["text"], "candidates": item["candidates"]})
    return items


def left_out_names(named, entities, template_name):
    """The names that narrow the question but that the chosen template cannot use, so its rows would answer a
    wider question: a circuit (named or cached) for a template with no circuit or race ("poles at Silverstone"
    -> career poles), and among the names this message gave, a second driver for a one-driver template, a team
    for a driver's template ("wins with Mercedes"), a driver for a team's template, or a second team or circuit
    (the extractor's "extra"). A template it does not know uses everything."""
    if template_name not in TEMPLATES:
        return []
    template = TEMPLATES[template_name]
    takes = template["needs"] + template["optional"]
    drivers = [driver["name"] for driver in named.get("drivers", [])]
    left_out = []
    if "driver_id" in takes and "driver_2_id" not in takes:
        left_out += drivers[1:]
    if "constructor_id" in takes and "driver_id" not in takes:
        left_out += drivers
    if "constructor" in named and "driver_id" in takes and "constructor_id" not in takes:
        left_out.append(named["constructor"]["name"])
    if "circuit" in entities and "circuit_id" not in takes and "race_id" not in takes:
        left_out.append(entities["circuit"]["name"])
    left_out += [item["name"] for item in named.get("extra", [])]
    return left_out


def left_out_text(names):
    """The reply when the query cannot use some of the names: say so instead of answering a wider question."""
    return ("The query for this kind of question cannot take " + " and ".join(names) + " into account, so its "
            "answer would be about something else. Ask without it, or about one driver, team or race at a time.")


def next_step(state, turn, items, retrieve, named):
    """After the cache is updated: ask about an ambiguous name, ask for a missing entity, open the prediction
    view, or run the template. No model is called here (answer_turn does that). `named` is what the message
    itself named; a "which one?" question keeps its drivers for the pick."""
    named_drivers = named.get("drivers", [])
    intent = state["intent"]
    entities = state["entities"]
    turn["entities"] = dict(entities)
    if len(items) > 0:
        state["pending"] = {"question": turn["question"], "items": items, "drivers": named_drivers}
        turn["candidates"] = items[0]["candidates"]
        return finish(turn, "clarify", ambiguous_text(items[0]))
    missing = still_missing(entities, intent)
    if len(missing) > 0:
        state["pending"] = {"question": turn["question"], "items": [], "drivers": named_drivers}
        return finish(turn, "clarify", missing_text(missing))
    if intent == INTENT_PODIUM_PREDICTION:
        driver = entities["drivers"][0]
        race = entities["race"]
        turn["prediction"] = {"driver": driver, "race": race, "given": read_given(turn["question"])}
        text = (PREDICTION_ROUTE_TEXT + " " + driver["name"] + ", " + str(race["year"]) + " " + race["name"]
                + ": the fields are filled in; check them and press Predict.")
        return finish(turn, "prediction", text)
    retrieval = retrieve(intent, entities)
    turn["retrieval"] = retrieval
    if retrieval["missing"]:
        state["pending"] = {"question": turn["question"], "items": [], "drivers": named_drivers}
        return finish(turn, "clarify", clarify_text(retrieval["missing"]))
    left_out = left_out_names(named, entities, retrieval["template"])
    if len(left_out) > 0:
        return finish(turn, "clarify", left_out_text(left_out))  # no model call: a wider answer would mislead
    turn["ctx"] = build_ctx(turn["question"], intent, entities, retrieval)
    if len(retrieval["rows"]) == 0:
        return finish(turn, "no_data", NO_DATA_TEXT)  # brief 2.b: no model call, the model never fills the gap
    return finish(turn, "answer", "")


def clarified_question(pending, reply):
    """What the models are asked after a clarifying question: the original question and the user's reply."""
    return pending["question"] + " (" + reply + ")"


def update_cache(state, turn, intent, named, entities, items, retrieve):
    """Store the merged entities as the new cache and carry on, unless they name a race the data does not
    hold (then the cache stays as it was)."""
    if "no_race" in entities:
        return finish(turn, "no_race", no_race_text(entities["no_race"]))
    # For the trace: a slot this message did not name came from the cache when its value is the cached one,
    # and from both when it changed ("And in 2018?": the 2018 race is the cached circuit plus this year).
    for slot in SLOTS:
        if slot in entities and slot not in named:
            if entities[slot] == state["entities"].get(slot):
                turn["from_cache"].append(slot)
            else:
                turn["from_both"].append(slot)
    state["entities"] = entities
    state["intent"] = intent
    return next_step(state, turn, items, retrieve, named)


def answer_the_pick(state, turn, pending, choice, retrieve, tables):
    """The reply picked a candidate of the pending question: put it in the cache and carry on."""
    item = pending["items"][0]
    turn["intent"] = state["intent"]
    turn["method"] = "clarification"
    turn["question"] = clarified_question(pending, turn["message"])
    place = place_in_question(pending["question"], item["text"], pending["drivers"])
    named = entities_of_choice(item["slot"], choice, pending["drivers"], place)
    entities, ambiguous = merge_entities(state["entities"], named, state["intent"], tables)
    return update_cache(state, turn, state["intent"], named, entities, ambiguous + pending["items"][1:], retrieve)


def understand(state, message, classify=classify, extract=extract_entities, retrieve=retrieve, tables=None):
    """One user message -> one turn dict, updating the state's cache. Calls no language model for the answer.

    Order: a reply to a pending "which one?" question, then the intent (a follow-up keeps the cached one),
    the entities (merged into the cache for a follow-up, replacing it for a new question), then
    clarification, prediction routing or retrieval. Out of scope, "unsure", a race the data does not hold and
    a database failure leave the cache and the cached intent as they were.
    """
    state["turns"] += 1
    turn = new_turn(state["turns"], message)
    pending = state["pending"]
    state["pending"] = None  # a clarifying question waits for one message only
    saved = (dict(state["entities"]), state["intent"], pending)
    try:
        if pending is not None and len(pending["items"]) > 0:
            choice = pick_candidate(message, pending["items"][0]["candidates"])
            if choice is not None:
                return answer_the_pick(state, turn, pending, choice, retrieve, tables)

        result = classify(message)
        turn["classifier"] = result
        turn["method"] = result.get("method", "")
        label = result["intent"]
        if label == "unsure" and turn["method"] == "rules_fallback":
            # The fallback rules also answer "unsure" when they cannot read the name tables: with Neo4j down,
            # this raises and the user is told the database is down instead of being asked to rephrase.
            get_tables()
        # A reply to a clarifying question ("Max Verstappen", "the 2019 German Grand Prix") continues the waiting
        # question when the classifier finds no new question in it: "none", "unsure" (the fallback rules give
        # a bare race that label) or the waiting question's own intent. Any other intent is a new question.
        replies = pending is not None and label in ["none", "unsure", state["intent"]]
        if not replies and (label == "unsure" or (label == "none" and state["intent"] is None)):
            return finish(turn, "rephrase", REPHRASE_TEXT)
        if label == INTENT_OUT_OF_SCOPE:
            turn["intent"] = label
            return finish(turn, "refusal", REFUSAL_TEXT)  # no retrieval, no trace, the cache is kept

        intent = label
        if label == "none" or replies:
            intent = state["intent"]  # brief 1.a: a follow-up that names no new intent keeps the cached one
        turn["intent"] = intent
        named = extract(message, intent)
        follow_up = replies or is_follow_up(label, named, message)
        if follow_up and len(named.get("ambiguous", [])) > 0 and len(state["entities"]) > 0:
            # A shared name in a follow-up is narrowed by the cached years ("What about Verstappen?" after a
            # 2023 question is Max).
            named = extract(message, intent, context=state["entities"])
        if named.get("no_race"):
            return finish(turn, "no_race", no_race_text(named["no_race"]))
        cache = state["entities"]
        if follow_up and not replies and label not in ["none", state["intent"]] \
                and PLACE_REFERENCES.search(normalise(message)) is None:
            # A follow-up with a new question type ("And how many poles did Hamilton get in 2020?" after a race
            # result) keeps the cached names and years, but not the race or its circuit unless it points back
            # to them ("there", "that race").
            cache = dict(cache)
            cache.pop("race", None)
            cache.pop("circuit", None)
        if label == "none" and not replies:
            intent = follow_up_intent(intent, named)
            if intent is None:
                return finish(turn, "rephrase", REPHRASE_TEXT)
            if intent != turn["intent"]:
                # The new intent asks about the named driver or team, so the cached one of the other kind goes.
                cache = dict(cache)
                cache.pop("drivers" if intent == "constructor_performance" else "constructor", None)
                turn["intent"] = intent
        named = race_as_circuit_and_year(named, intent, tables)

        if follow_up:
            entities, ambiguous = merge_entities(cache, named, intent, tables)
            # A complete question of its own (nothing missing, and more than a name: "How many points did Norris
            # score in 2024?") is not glued to the waiting one; a reply such as "Lando Norris" is.
            stands_alone = label not in ["none", "unsure"] and named.get("missing") == [] and \
                len(words_without_names(message, tables)) > 3
            if pending is not None and not stands_alone:
                turn["question"] = clarified_question(pending, message)
        else:
            entities, ambiguous = merge_entities({}, named, intent, tables)
        return update_cache(state, turn, intent, named, entities, ambiguous + ambiguous_items(named, tables), retrieve)
    except (Neo4jError, DriverError):
        # The database is down (or failed): say so, and leave the conversation as it was, a waiting
        # clarifying question included.
        state["entities"], state["intent"], state["pending"] = saved
        return finish(turn, "db_down", DB_DOWN_TEXT)


# ---------------------------------------------------------------- the answer (brief 3.a, 3.b)

def answer_turn(turn, model_a, model_b, compare=compare_models):
    """The two chosen models answer from the identical prompt, side by side. Only an "answer" turn calls them:
    refusals, clarifications, empty results and prediction routing have their fixed text already.
    A failed call or a missing key comes back with error "API connection error" and the rows read out."""
    if turn["kind"] == "answer":
        left, right = compare(turn["ctx"], model_a, model_b)
        turn["answers"] = [left.to_log(), right.to_log()]
    return turn


def run_turn(state, message, model_a, model_b, compare=compare_models, classify=classify,
             extract=extract_entities, retrieve=retrieve, tables=None):
    """One chat turn from start to end: understand the message, answer it, and add it to the history."""
    turn = understand(state, message, classify, extract, retrieve, tables)
    answer_turn(turn, model_a, model_b, compare)
    state["history"].append(turn)
    return turn
