"""metrics.py - the scores of the LLM comparison (brief section 6, Member 3).

correctness   share of the expected values (eval/llm_answer_key.json) that the answer states.
coverage      share of all values in the gold rows that the answer repeats (informative, not a target).
faithfulness  1 when the answer has no number and no F1 name missing from the context, else 0; with the
              unsupported items listed, for the error analysis.
refusal       whether an answer is the fixed out-of-scope refusal.
explanation fidelity  which features an explanation names, against the top contributions of the prediction.
causal hint   a heuristic for the qualitative sheet; the raters make the final call.

Matching rules
- Accents and case are ignored ("Perez" matches "Pérez").
- A full name also matches its distinctive last word ("Hamilton", "Haas").
- A number matches when it is equal, or equal after rounding to the decimals the answer shows (0.8312 ->
  "0.83"), or is the same share given as a percentage (0.831 -> "83.1%"). Rounding a decimal to a whole
  number is not accepted: the task says to copy numbers exactly.
- List cells are read as their parts: "Ayrton Senna (6)" is the name Ayrton Senna and the number 6.
- An F1 name is any entry of llm/f1_names.txt (drivers, constructors, circuits, Grand Prix names).
"""
import json
import os
import re
import unicodedata
from functools import lru_cache

from llm.contract import REFUSAL_TEXT, normalize_ctx

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES_PATH = os.path.join(HERE, "f1_names.txt")
FEATURE_SPECS_PATH = os.path.join(os.path.dirname(HERE), "models", "feature_specs.json")

# ------------------------------------------------------------------ text helpers
def strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in text if not unicodedata.combining(c))


def fold(text: str) -> str:
    text = strip_accents(text).replace("’", "'").replace("–", "-").replace("—", "-")
    return " ".join(text.casefold().split())


def contains_phrase(haystack_folded: str, phrase: str) -> bool:
    p = fold(phrase)
    return bool(p) and re.search(r"(?<![\w])" + re.escape(p) + r"(?![\w])", haystack_folded) is not None


# ------------------------------------------------------------------ numbers
NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
_NUM = re.compile(r"(?<![\w.])(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)(\s*(?:%|percent\b))?",
                  re.IGNORECASE)
_NOT_FIGURES = re.compile(r"\bF1\b|\bFormula\s*(?:1|One)\b|\bQ[123]\b|\bTop[- ]?(?:\d+|three|five|ten)\b",
                          re.IGNORECASE)


_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
         "ninety": 90}
_COMPOUND = re.compile(r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[- ‑]"
                       r"(one|two|three|four|five|six|seven|eight|nine)\b", re.IGNORECASE)


ORDINAL_WORDS = {w: i for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth".split(), 1)}


_LIST_MARKER = re.compile(r"(?m)^[ \t]*[*_]*\d{1,2}[.)][*_]*[ \t]+")


def extract_numbers(text: str, ordinals: bool = False) -> list[tuple[float, int, bool]]:
    """(value, decimals shown, is_percent) for each figure in the text, incl. number words and 2nd/P2.
    ordinals=True also reads "third" as 3: used for correctness only, because in faithfulness "a second"
    would be a false alarm."""
    text = _NOT_FIGURES.sub(" ", text)
    text = _LIST_MARKER.sub(" ", text)                        # "1. Felipe Nasr" -> list numbering, not a figure
    text = re.sub(r"\b(?:the|these|those) two\b", " ", text, flags=re.IGNORECASE)  # "the two teammates"
    text = re.sub(r"\b[PpGg](\d+)\b", r"\1", text)            # P1, G3 -> 1, 3
    text = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1", text)  # 2nd -> 2
    text = _COMPOUND.sub(lambda m: str(_TENS[m[1].lower()] + NUMBER_WORDS[m[2].lower()]), text)  # twenty-three
    out = []
    for m in _NUM.finditer(text):
        raw = m.group(1).replace(",", "")
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        out.append((float(raw), decimals, bool(m.group(2))))
    for word in re.findall(r"\b[a-z]+\b", text.lower()):  # whole words: "top_three_by_points" is a name
        if word in NUMBER_WORDS and word not in ("one",):  # "one" is too often a pronoun
            out.append((float(NUMBER_WORDS[word]), 0, False))
        elif ordinals and word in ORDINAL_WORDS:
            out.append((float(ORDINAL_WORDS[word]), 0, False))
    return out


def number_matches(answer_num: tuple[float, int, bool], gold: float) -> bool:
    value, decimals, is_pct = answer_num
    gold = float(gold)
    if abs(value - gold) < 1e-9:
        return True
    if decimals > 0 and abs(round(gold, decimals) - value) < 1e-9:
        return True
    is_share = 0.0 <= gold <= 1.0 and (not gold.is_integer() or is_pct)
    if is_share:
        pct = gold * 100
        if abs(pct - value) < 1e-9 or abs(round(pct, decimals) - value) < 1e-9:
            return True
    return False


def _as_number(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str) and re.fullmatch(r"-?\d+(?:\.\d+)?", v.strip()):
        return float(v)
    return None


# Cells that hold a name and numbers: "Ayrton Senna (6)", "Max Verstappen: 388.5 points, 10 wins",
# "Carlos Sainz (McLaren to Ferrari)".
_CELL_PATTERNS = [
    re.compile(r"^(?P<a>.+?) \((?P<b>[^()]+?) to (?P<c>[^()]+?)\)$"),
    re.compile(r"^(?P<a>.+?): (?P<b>-?\d+(?:\.\d+)?) points, (?P<c>\d+) wins?$"),
    re.compile(r"^(?P<a>.+?) \((?P<b>\d+)\)$"),
]


def atoms(value):
    """The single values in a cell or row: nested lists and dicts flattened, list cells split. Skips None
    and booleans (a flag such as fastest_lap is conveyed by wording, not by a value)."""
    if isinstance(value, dict):
        for v in value.values():
            yield from atoms(v)
    elif isinstance(value, list):
        for v in value:
            yield from atoms(v)
    elif value is None or isinstance(value, bool):
        return
    elif isinstance(value, str):
        for pattern in _CELL_PATTERNS:
            m = pattern.match(value.strip())
            if m:
                for part in m.groups():
                    n = _as_number(part)
                    yield part if n is None else (int(n) if n.is_integer() else n)
                return
        yield value
    else:
        yield value


# ------------------------------------------------------------------ names lexicon
_COMMON_WORDS = {
    "hill", "brown", "young", "bell", "rose", "field", "power", "will", "may", "long", "green", "white",
    "black", "grey", "gray", "king", "love", "speed", "pace", "rain", "march", "spirit", "eagle", "shadow",
    "ensign", "arrows", "fry", "bird", "hunt", "south", "west", "north", "east", "miles", "lane",
    "moss", "rich", "sole", "light", "early", "made", "grand", "prix", "park", "ring", "city", "team",
    "racing", "circuit", "international", "autodromo", "nazionale", "autodrome", "de", "di", "del",
    "driver",  # a constructor once raced under this word; in answers it is the common noun
}


@lru_cache(maxsize=1)
def f1_lexicon():
    """Folded F1 names from f1_names.txt, plus the distinctive surname of every driver."""
    names = set()
    section = ""
    with open(NAMES_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("["):
                section = line.strip("[]")
                continue
            names.add(fold(line))
            surname = fold(line.split()[-1])
            if section == "drivers" and len(surname) > 3 and surname not in _COMMON_WORDS:
                names.add(surname)
    return frozenset(n for n in names if len(n) > 2 and n not in _COMMON_WORDS)


def names_in(text, lexicon=None):
    """Lexicon phrases found in the text; a phrase inside a longer found phrase is dropped."""
    lex = f1_lexicon() if lexicon is None else lexicon
    t = fold(text)
    found = {n for n in lex if n in t and contains_phrase(t, n)}
    return {n for n in found if not any(n != m and contains_phrase(m, n) for m in found)}


# ------------------------------------------------------------------ correctness
DEFAULT_GOLD_ROWS = 3
# Rank and label columns are conveyed by wording ("won", "finished second"), which digit matching cannot
# check, so coverage leaves them out. They still count as context for faithfulness.
RANK_COLUMNS = {"finish", "qualifying_position", "fact", "race"}


def facts_of(values):
    """[{kind: number|name, value}] without repeats."""
    facts, seen = [], set()
    for v in values:
        n = _as_number(v)
        if n is not None and n.is_integer():
            n = int(n)
        fact = {"kind": "number", "value": n} if n is not None else {"kind": "name", "value": str(v)}
        key = (fact["kind"], fact["value"])
        if key not in seen:
            seen.add(key)
            facts.append(fact)
    return facts


def row_facts(rows, gold_rows=DEFAULT_GOLD_ROWS):
    """Every value of the first gold_rows rows (rank and label columns left out): coverage's facts."""
    values = []
    for row in rows[:gold_rows]:
        values += list(atoms({c: v for c, v in row.items() if c not in RANK_COLUMNS}))
    return facts_of(values)


_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december"]


def name_found(name, answer_folded):
    if contains_phrase(answer_folded, name) or contains_phrase(answer_folded, name + "s"):  # "Accident(s)"
        return True
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", name.strip()[:10]) if len(name) >= 10 else None
    if m:  # an ISO date: accept "28 July 2019" and "July 28, 2019"
        y, mo, d = int(m[1]), int(m[2]), int(m[3])
        return (str(y) in answer_folded and _MONTHS[mo - 1] in answer_folded
                and re.search(rf"\b{d}\b", answer_folded) is not None)
    # "Lewis Hamilton" -> "Hamilton" is enough; "Haas F1 Team" -> "Haas" is enough
    parts = [p for p in fold(name).split() if len(p) > 3 and p not in _COMMON_WORDS]
    if len(fold(name).split()) >= 2 and parts:
        return any(contains_phrase(answer_folded, p) for p in parts)
    return False


def score_facts(answer, facts):
    if not facts:
        return {"score": None, "found": [], "missing": []}
    a_fold = fold(answer)
    nums = extract_numbers(answer, ordinals=True)
    found, missing = [], []
    for f in facts:
        ok = (any(number_matches(n, f["value"]) for n in nums) if f["kind"] == "number"
              else name_found(f["value"], a_fold))
        (found if ok else missing).append(f["value"])
    return {"score": round(len(found) / len(facts), 4), "found": found, "missing": missing}


def correctness(answer, expected):
    """Share of the expected values (the answer key of one question) that the answer states."""
    return score_facts(answer, facts_of(expected))


def coverage(answer, rows, gold_rows=DEFAULT_GOLD_ROWS):
    """Share of all values in the first gold rows that the answer repeats."""
    return score_facts(answer, row_facts(rows, gold_rows))


# ------------------------------------------------------------------ faithfulness
def context_text(ctx):
    c = normalize_ctx(ctx)
    bits = [c["question"], c["scope"], *map(str, atoms(c["entities"])), *map(str, atoms(c["params"])),
            *map(str, atoms(c["rows"])), *[str(k) for r in c["rows"] for k in r]]
    return " \n ".join(bits)


def context_numbers(ctx):
    """Every figure the context holds: row values, entity and parameter values, and figures in the text of
    the question, the scope and text cells (a lap time "1:16.645", "Senna (6)")."""
    c = normalize_ctx(ctx)
    values = list(atoms([c["rows"], c["entities"], c["params"]]))
    nums = [n for n in (_as_number(v) for v in values) if n is not None]
    columns = [k.replace("_", " ") for r in c["rows"] for k in r]  # "top_three_by_points": "the top three"
    text = " ".join([c["question"], c["scope"]] + columns + [v for v in values if isinstance(v, str)])
    nums += [n[0] for n in extract_numbers(text)]
    return nums


def unsupported_numbers(answer, context_nums):
    return [n[0] for n in extract_numbers(answer) if not any(number_matches(n, g) for g in context_nums)]


def faithfulness(answer, ctx, lexicon=None):
    """Unsupported numbers and names in the answer. score = 1.0 if there are none, else 0.0."""
    bad_numbers = unsupported_numbers(answer, context_numbers(ctx))
    ctx_fold = fold(context_text(ctx))
    bad_names = sorted(n for n in names_in(answer, lexicon) if not _name_supported(n, ctx_fold))
    return {"score": 0.0 if (bad_numbers or bad_names) else 1.0,
            "unsupported_numbers": bad_numbers, "unsupported_names": bad_names}


def _name_supported(name, ctx_fold):
    """In the context as written, by its surname ("Hamilton"), or by all its distinctive words ("Monaco Grand
    Prix" when the context names the Circuit de Monaco)."""
    if contains_phrase(ctx_fold, name):
        return True
    parts = name.split()
    if len(parts) >= 2 and contains_phrase(ctx_fold, parts[-1]) and parts[-1] not in _COMMON_WORDS:
        return True
    distinctive = [p for p in parts if p not in _COMMON_WORDS and len(p) > 2]
    if not distinctive or len(distinctive) == len(parts):
        return False
    return all(contains_phrase(ctx_fold, p) for p in distinctive)


# ------------------------------------------------------------------ refusal / insufficient
def is_refusal(answer: str) -> bool:
    a = fold(answer)
    return a == fold(REFUSAL_TEXT) or "don't have the knowledge" in a or "do not have the knowledge" in a


_INSUFFICIENT = re.compile(
    r"insufficient|not (?:enough|included|in the (?:context|data|rows|records))|(?:doesn|don)'?t (?:include|contain|cover|say|show|have|provide)|"
    r"(?:does|do) not (?:include|contain|cover|say|show|have|provide)|did not return|didn'?t return|no (?:data|information|record)|"
    r"can'?t (?:tell|say|answer)|cannot (?:tell|say|answer)|not available|isn'?t (?:in|available)|unable to",
    re.IGNORECASE)


def says_insufficient(answer: str) -> bool:
    return bool(_INSUFFICIENT.search(strip_accents(answer).replace("’", "'")))  # curly apostrophes


# ------------------------------------------------------------------ explanation fidelity
# Paraphrases of each feature, besides its label in feature_specs.json (features_mentioned adds the label).
# Each is specific to one feature: "podium rate" alone would match both the driver's and the circuit's.
FEATURE_ALIASES = {
    "grid_pos": ["starting position", "grid slot", "started from p", "starts from p", "starting spot", "grid_pos"],
    "pit_lane_start": ["pit lane start", "from the pit lane", "pit_lane_start"],
    "quali_pos": ["qualified", "quali position", "quali_pos"],
    "quali_gap_pct": ["gap to the fastest", "qualifying gap", "gap to pole", "quali_gap_pct"],
    "drv_points_share": ["his points share", "driver's points share", "share of the leader's points",
                         "drv_points_share"],
    "drv_champ_pos": ["his championship position", "driver's championship position", "drv_champ_pos"],
    "team_points_share": ["team's points share", "share of the leading team", "team_points_share"],
    "team_champ_pos": ["team's championship position", "constructors' championship position", "team_champ_pos"],
    "first_race_of_season": ["season opener", "first_race_of_season"],
    "drv_form_podium_rate": ["his recent podium", "podium rate in the last", "driver's podium rate",
                             "drv_form_podium_rate"],
    "drv_form_avg_finish": ["his average finish", "driver's average finish", "drv_form_avg_finish"],
    "drv_form_dnf_rate": ["his retirement rate", "driver's retirement rate", "drv_form_dnf_rate"],
    "is_rookie": ["rookie", "debut", "is_rookie"],
    "team_form_podiums_per_race": ["podiums per race", "team_form_podiums_per_race"],
    "team_form_avg_best_finish": ["average best finish", "team_form_avg_best_finish"],
    "team_form_dnf_rate": ["team's retirement rate", "team_form_dnf_rate"],
    "career_starts": ["career starts", "races started", "career_starts"],
    "circuit_podium_rate": ["podium rate at the circuit", "record at this circuit", "circuit_podium_rate"],
    "first_visit_circuit": ["first visit", "never raced at", "first_visit_circuit"],
}


@lru_cache(maxsize=1)
def feature_labels():
    """feature -> its label in models/feature_specs.json (the words the explanation prompt uses)."""
    if not os.path.exists(FEATURE_SPECS_PATH):
        return {}
    with open(FEATURE_SPECS_PATH, encoding="utf-8") as f:
        return {feature: spec["label"] for feature, spec in json.load(f).items()}


def label_to_feature(label):
    for feature, text in feature_labels().items():
        if fold(text) == fold(label):
            return feature
    return label


def features_mentioned(text):
    """The features a text names, by their label in feature_specs.json or a common paraphrase."""
    t = fold(text)
    named = set()
    for feature, aliases in FEATURE_ALIASES.items():
        words = aliases + ([feature_labels()[feature]] if feature in feature_labels() else [])
        if any(fold(a) in t for a in words):
            named.add(feature)
    return named


def explanation_fidelity(explanation, case, k=3):
    """For one explanation case (eval/results/explanation_cases.json: top_up and top_down with label and shap).

    recall_at_k  share of the k largest |SHAP| contributions that the explanation names;
    precision    share of the named features that are among the listed pushes up and down.
    """
    pushes = case["top_up"] + case["top_down"]
    listed = {label_to_feature(p["label"]) for p in pushes}
    ranked = sorted(pushes, key=lambda p: abs(p["shap"]), reverse=True)
    top_k = [label_to_feature(p["label"]) for p in ranked[:k]]
    named = features_mentioned(explanation)
    return {"recall_at_k": round(len(named & set(top_k)) / len(top_k), 4) if top_k else None,
            "precision": round(len(named & listed) / len(named), 4) if named else None,
            "named": sorted(named), "top_k": top_k}


_CAUSAL = re.compile(
    r"\bbecause\b|\bcaus(?:e|ed|es|ing)\b|\bdue to\b|\bled to\b|\bleads? to\b|\bresult(?:ed|s)? in\b|\bthanks to\b|"
    r"\bguarantee|\bensur(?:e|ed|es)\b|\bmade (?:him|her|them|it)\b|\bthe reason\b|\bwhich is why\b|\bso (?:he|she|they) (?:will|would)\b|"
    r"\bdrives? (?:the|his|her) (?:chance|result)",
    re.IGNORECASE)


_NEGATED = re.compile(r"\b(?:not|never|no|nor|rather than|without)\b|n't\b", re.IGNORECASE)
_ABOUT_THRESHOLD = re.compile(r"threshold|cut-?off|class\b", re.IGNORECASE)


def causal_hints(text: str) -> list[str]:
    """Causal phrases that make a claim. Skipped: negated ones ("does not claim they cause") and "because"
    clauses about the decision threshold ("in the podium class because it is above the 33.1% threshold"),
    which explain the label, not the race."""
    hits = []
    for m in _CAUSAL.finditer(text):
        before = text[max(0, m.start() - 60): m.start()]
        before = re.split(r"[.;!?]\s", before)[-1]          # same sentence only
        if _NEGATED.search(before):
            continue
        if m.group(0).lower() == "because" and _ABOUT_THRESHOLD.search(text[m.end(): m.end() + 70]):
            continue
        hits.append(m.group(0))
    return hits


def causal_hint(text: str) -> bool:
    """Heuristic only: the qualitative sheet's causal flag is still set by the raters."""
    return bool(causal_hints(text))
