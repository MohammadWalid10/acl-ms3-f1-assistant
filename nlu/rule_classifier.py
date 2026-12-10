"""rule_classifier.py - the rule-based intent classifier (brief 1.a, the first of the two classifiers).

classify_rules(message) -> {"intent": "race_result", "method": "rules", "raw": "rule 8 race_result: won"}

Keyword rules are checked in a fixed order and the first that matches wins. "raw" names the rule and the
words that decided it, so the error analysis can say why a message got its label. Besides the 11 labels it
can answer "none" (a short follow-up that names no new intent, e.g. "And in 2020?") and "unsure".
"""
import re

from nlu.entities import YEAR, mentions, words_without_names
from nlu.names import get_tables, normalise

# Why this order:
#  1 nothing to read                      -> unsure
#  2 data the graph does not hold          -> out_of_scope, before any F1 word can claim the message
#  3 prediction words                      before 8, so "podium" in "will he get a podium" is a prediction
#  4 two drivers compared                  before 11, so "points" in "who scored more points, A or B" is h2h
#  5-7 pit stops, qualifying, retirements  their words are specific, and they also use "race" and "points"
#  8 a result word plus a race             before 9-11, which share "won" and "wins"
#  9 circuit facts (needs a circuit)
# 10 a whole season (only when no driver or team is named, else it is their record)
# 11 a record: a team alone -> constructor_performance, a driver or "he"/"she" -> driver_performance (no one named -> 12-13)
# 12 a short follow-up (a cue such as "and" or "what about", or a bare name or year) -> none
# 13 anything else: unsure when it is about F1, out_of_scope when it is not
# "earn" is money only after "how much": "How many points did he earn?" is a record question.
OUT_OF_SCOPE = re.compile(
    r"\b(weather|rain\w*|wet|temperature|tyres?|tires?|compounds?|lap \d+|(?<!fastest )(?<!quickest )lap times?|"
    r"sprints?|salar\w+|"
    r"how much .*\bearns?|earnings|paid|contracts?|net worth|standings|pizza|restaurants?|recipes?|cook\w*|food|hotels?|"
    r"movies?|films?|songs?|music|football|soccer|basketball|tennis|stocks?|bitcoin|crypto|poems?|"
    r"capital of)\b")

PREDICTION = re.compile(r"\b(predict\w*|chances?|odds|likely|likelihood|probability)\b")
# "Will / could / would ... podium" is a prediction too, unless the race is already over ("Could you tell me
# who was on the podium ...").
MODAL_PODIUM = re.compile(r"\b(will|could|would)\b.*\b(podium|top three|top 3)\b")
PAST = re.compile(r"\b(was|were|did|had)\b")

# Rules 4-7: (intent, words).
TOPIC_RULES = [
    ("head_to_head", re.compile(
        r"\b(vs|versus|compare\w*|comparison|head to head|ahead|against|beat|beats|teammates?|"
        r"out ?qualif\w*)\b")),
    ("pit_stops", re.compile(r"\b(pit|pits|pitstops?|stops?)\b")),
    ("qualifying_grid", re.compile(r"\b(poles?|qualif\w*|grid|front row|q1|q2|q3|places gained)\b")),
    ("retirements", re.compile(
        r"\b(retir\w*|dnfs?|did not finish|didn t finish|fail\w* to finish|mechanical|"
        r"failures?|crash\w*|accidents?)\b")),
]

RESULT_WORDS = re.compile(
    r"\b(who won|won|winner|winners|win|podium|top 10|top ten|top 3|top three|fastest lap|finished|results?)\b")
GRAND_PRIX = re.compile(r"\b(grand prix|gp)\b")
CIRCUIT_WORDS = re.compile(
    r"\b(where is|where s|located|location|held|hosted|hosts?|won the most|most wins|first race|last race|"
    r"first grand prix|last grand prix|first held|last held)\b")
SEASON_WORDS = re.compile(
    r"\b(champions?|championships?|title|points leader|led the championship|how many races|races were held|"
    r"changed teams|switched teams|moved teams|different winners|different drivers|seasons?|calendar)\b")
RECORD_WORDS = re.compile(
    r"\b(wins?|won|victories|podiums?|points?|starts?|started|races?|average|finish\w*|reliab\w*|career|"
    r"records?|scored?|scoring|perform\w*|results?|best|worst)\b")
PRONOUNS = re.compile(r"\b(he|him|his|she|her|they|them|their|it|its)\b")
# "he" or "she" can only be a driver, so "How many points did he score in 2019?" is a driver's record.
DRIVER_PRONOUNS = re.compile(r"\b(he|him|his|she|her)\b")
F1_WORDS = re.compile(
    r"\b(f1|formula|races?|racing|drivers?|teams?|constructors?|circuits?|tracks?|grand prix|grands prix|gp|"
    r"championships?|season|laps?|pit|podium|pole|qualifying)\b")

# Rule 12: a follow-up starts with one of these cues and is at most FOLLOW_UP_WORDS long, names not counted
# ("And in 2020?", "What about Norris?"), or is only a name or a year of at most BARE_FOLLOW_UP_WORDS
# ("Hamilton?", "2021?").
# Without the cue, a short message like "How did Verstappen do in 2023?" is a new question.
FOLLOW_UP_CUE = re.compile(r"^(and|what about|how about|what of|same for|same|now|also|then|instead)\b")
FOLLOW_UP_WORDS = 6
BARE_FOLLOW_UP_WORDS = 3


def answer(intent, rule, match_text):
    return {"intent": intent, "method": "rules", "raw": rule + ": " + match_text}


def classify_rules(message, tables=None):
    """The intent of `message` by the ordered rules above (see the top of the file for the output)."""
    if tables is None:
        tables = get_tables()
    text = normalise(message)

    # 1. Nothing to read ("2021?" has a digit, so it goes on to rule 12).
    if text == "":
        return answer("unsure", "rule 1 empty", "")

    # 2. A season after the data ends, or something the graph does not hold.
    for year in re.findall(YEAR, text):
        if int(year) > 2024:
            return answer("out_of_scope", "rule 2 year after 2024", year)
    match = OUT_OF_SCOPE.search(text)
    if match:
        return answer("out_of_scope", "rule 2 not in the graph", match.group(0))

    # 3. A prediction.
    match = PREDICTION.search(text) or (MODAL_PODIUM.search(text) if not PAST.search(text) else None)
    if match:
        return answer("podium_prediction", "rule 3 prediction", match.group(0))

    # 4-7. Topics with their own words.
    for number, (intent, pattern) in enumerate(TOPIC_RULES, start=4):
        match = pattern.search(text)
        if match:
            return answer(intent, "rule " + str(number) + " " + intent, match.group(0))

    kinds = mentions(message, tables)

    # 8. A result word and a race (a Grand Prix, or a circuit and a year).
    match = RESULT_WORDS.search(text)
    names_a_race = "race" in kinds or ("circuit" in kinds and "year" in kinds) or GRAND_PRIX.search(text)
    if match and names_a_race:
        return answer("race_result", "rule 8 race_result", match.group(0))

    # 9. A fact about a circuit.
    match = CIRCUIT_WORDS.search(text)
    if match and "circuit" in kinds:
        return answer("circuit_info", "rule 9 circuit_info", match.group(0))

    # 10. A whole season, when no driver or team is named.
    match = SEASON_WORDS.search(text)
    if match and "driver" not in kinds and "team" not in kinds:
        return answer("season_history", "rule 10 season_history", match.group(0))

    # 11. A driver's or a team's record (a record word with no one named goes on to rules 12-13).
    match = RECORD_WORDS.search(text)
    if match and ("driver" in kinds or DRIVER_PRONOUNS.search(text)):
        return answer("driver_performance", "rule 11 driver record", match.group(0))
    if match and "team" in kinds:
        return answer("constructor_performance", "rule 11 team record", match.group(0))

    # 12. A short follow-up: "And in 2020?", "What about Norris?", "What about him?", "2021?".
    pronoun = PRONOUNS.search(text)
    words = len(text.split())
    # A cued follow-up is counted without its names: "And at the 2021 British Grand Prix?" is 3 words, not 7.
    cued = FOLLOW_UP_CUE.search(text) and len(words_without_names(message, tables)) <= FOLLOW_UP_WORDS
    if (cued or words <= BARE_FOLLOW_UP_WORDS) and (len(kinds) > 0 or pronoun):
        return answer("none", "rule 12 follow-up", ", ".join(sorted(kinds)) or pronoun.group(0))

    # 13. Anything else.
    match = F1_WORDS.search(text)
    if len(kinds) > 0 or match:
        return answer("unsure", "rule 13 about F1 but unclear", ", ".join(sorted(kinds)) or match.group(0))
    return answer("out_of_scope", "rule 13 not about F1", "")
