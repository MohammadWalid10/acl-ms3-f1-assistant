"""entities.py - pulls the entities out of a user's message (brief 1.b).

extract_entities(message, intent) returns only the keys the message names, with Member 2's names:
    "drivers"     [{"id", "name"}, ...]   in the order the message names them (two for head_to_head)
    "constructor" {"id", "name"}
    "circuit"     {"id", "name"}
    "race"        {"id", "name", "year"}
    "season", "year_from", "year_to"      ints
    "no_race"     "2020 Monaco Grand Prix": a race the message names that the data does not hold (it then
                  counts as given, so "missing" does not ask for it again)
and always:
    "missing"     what the intent still needs, e.g. ["race"], ["second driver"], ["race or driver"]
    "ambiguous"   [{"text": "Hamilton", "candidates": [{"id", "name", "years": "2007-2024"}, ...]}]
A pronoun ("he", "they") fills nothing: the app takes that entity from the conversation so far.

The work goes in this order, and each step blanks out the words it used so a later step cannot reuse them:
races, years, then names (teams, circuits and drivers' full names together, longest first; then surnames),
then a circuit plus one year becomes a race when the intent needs one, then the missing entities.
"""
import re

from nlu.intents import INTENTS
from nlu.names import CIRCUIT_ALIASES, DRIVER_ALIASES, TEAM_ALIASES, get_tables, normalise

# A year is a 4-digit 19xx or 20xx number standing on its own (not part of "20210" or "P2019").
YEAR = r"\b((?:19|20)\d\d)\b"

# One rule per way of writing years, tried in this order; the first that matches wins.
# Each rule: (pattern, the keys its years fill in, a shift added to each).
#   "before 2020" means up to 2019 (shift -1); "after 2015" means from 2016 (shift +1).
# Two years joined by a word ("from 2000 until 2004") are a range, before the one-ended rules can take one.
YEAR_RULES = [
    (re.compile(r"\bafter\s+" + YEAR + r"\s+and\s+before\s+" + YEAR, re.IGNORECASE),
     ["year_from", "year_to"], [1, -1]),
    (re.compile(r"(?:between\s+)?" + YEAR + r"\s*(?:and|to|until|till|through|up to|-|–)\s*" + YEAR,
                re.IGNORECASE),
     ["year_from", "year_to"], [0, 0]),
    # One end only; "the" may come before the year ("since the 2015 season").
    (re.compile(r"\b(?:before|prior to|pre)[\s-]+(?:the\s+)?" + YEAR, re.IGNORECASE), ["year_to"], [-1]),
    (re.compile(r"\b(?:until|till|up to|through)\s+(?:the\s+)?" + YEAR, re.IGNORECASE), ["year_to"], [0]),
    (re.compile(r"\b(?:since|from)\s+(?:the\s+)?" + YEAR, re.IGNORECASE), ["year_from"], [0]),
    (re.compile(r"\bafter\s+(?:the\s+)?" + YEAR, re.IGNORECASE), ["year_from"], [1]),
]

# Surnames that are also ordinary words: they name a driver only as part of a full name ("Paddy Driver"),
# so "Which driver won ..." names nobody and "race pace" is not Carlos Pace. Famous surnames (Hill, Hunt,
# Moss) stay: people ask about them by surname.
COMMON_WORD_SURNAMES = {"driver", "may", "miles", "love", "mass", "green", "brown", "rose", "bell", "ward",
                        "reed", "brooks", "oliver", "parsons", "pace", "speed", "england", "holland", "said",
                        "cross", "force", "courage", "duke", "hall", "stuck"}

# A year straight after a Grand Prix name that starts a range ("British Grand Prix 2014-2020") is not a race.
NOT_A_RANGE = r"(?! (?:and |to |until |till |through |up to )?(?:19|20)\d\d\b)"

# year_window() when the message gives no year.
NO_YEARS = (0, 9999)

# Team names that are also ordinary words ("they're" normalises to "they re", "the hybrid era").
COMMON_WORD_TEAMS = {"re", "era", "bar", "march", "life", "spirit", "token", "shadow", "eagle", "elder", "ram"}


def extract_years(text):
    """{"year_to": 2019, "consumed": ["2020"]} for "... before 2020?"; {"consumed": []} when there is no year."""
    found = re.findall(YEAR, text)
    # Three or more years ("in 2014, 2015 and 2016") run from the first to the last.
    if len(found) >= 3:
        years = [int(year) for year in found]
        return {"year_from": min(years), "year_to": max(years), "consumed": found}

    for pattern, keys, shifts in YEAR_RULES:
        match = pattern.search(text)
        if match:
            years = sorted(int(year) for year in match.groups())  # "between 2021 and 2014" still runs forwards
            result = {}
            for key, year, shift in zip(keys, years, shifts):
                result[key] = year + shift
            result["consumed"] = list(match.groups())
            return result

    # No wording around the years: two years make a range, one year is a season.
    if len(found) >= 2:
        years = [int(year) for year in found]
        return {"year_from": min(years), "year_to": max(years), "consumed": found}
    if len(found) == 1:
        return {"season": int(found[0]), "consumed": found}
    return {"consumed": []}


def blank(text, start, end):
    """Replace text[start:end] with '#'s of the same length, so it is used once and positions do not move."""
    return text[:start] + "#" * (end - start) + text[end:]


# Step 1 -----------------------------------------------------------------------------------------------------

def match_race(text, tables):
    """Find "2019 German Grand Prix", "German GP 2019" or "German Grand Prix in 2019".
    Returns (race, text, no_race).

    A Grand Prix with a year the graph has no race for gives no race but no_race = "2020 Monaco Grand Prix",
    so the app says the data has no such race instead of asking for one; only its name is blanked, so the
    year is still read as a season. A name followed by a range ("British Grand Prix 2014-2020") is not one
    race: both years are left to extract_years.
    """
    races = {}
    display = {}
    for race in tables["races"]:
        races[(normalise(race["name"]), race["year"])] = race
        display[normalise(race["name"])] = race["name"]
    names = sorted({name for name, year in races}, key=len, reverse=True)
    for name in names:
        for written in [name, name.replace("grand prix", "gp")]:
            pattern = (r"\b(?:" + YEAR + r" (?:the )?" + written + "|"
                       + written + r" (?:in )?(?:the )?" + YEAR + NOT_A_RANGE + r")\b")
            match = re.search(pattern, text)
            if match is None:
                continue
            year = int(match.group(1) or match.group(2))
            race = races.get((name, year))
            if race is None:
                start = text.index(written, match.start())
                return None, blank(text, start, start + len(written)), str(year) + " " + display[name]
            found = {"id": race["id"], "name": race["name"], "year": race["year"]}
            return found, blank(text, *match.span()), None
    return None, text, None


# Steps 3-5 --------------------------------------------------------------------------------------------------

def name_phrases(tables):
    """Every whole name a message may use, normalised: phrase -> (slot, rows, display text).

    Teams (names, refs, aliases), circuits (names, cities, refs, aliases) and drivers' full names and aliases.
    An alias replaces whatever the phrase meant before ("barcelona" is the Catalunya circuit, not the city's
    two old street circuits). A circuit ref that is also a surname ("villeneuve") is left to the drivers.
    """
    surnames = {normalise(row["surname"]) for row in tables["drivers"]}
    phrases = {}

    def add(text, slot, row):
        phrase = normalise(text)
        if phrase == "" or phrase in COMMON_WORD_TEAMS:
            return
        if phrase not in phrases:
            phrases[phrase] = (slot, [], text)
        if phrases[phrase][0] == slot and row not in phrases[phrase][1]:
            phrases[phrase][1].append(row)

    by_id = {}
    for row in tables["constructors"]:
        by_id[("team", row["id"])] = row
        add(row["name"], "team", row)
        add(row["ref"], "team", row)
    for row in tables["circuits"]:
        by_id[("circuit", row["id"])] = row
        add(row["name"], "circuit", row)
        add(row["city"], "circuit", row)
        if normalise(row["ref"]) not in surnames:
            add(row["ref"], "circuit", row)
    for row in tables["drivers"]:
        by_id[("driver", row["id"])] = row
        add(row["name"], "driver", row)
    # A Grand Prix named without a year ("the British Grand Prix") means the circuits that held it; one with a
    # year was already taken as a race by match_race.
    for race in tables["races"]:
        if ("circuit", race["circuit_id"]) in by_id:
            circuit = by_id[("circuit", race["circuit_id"])]
            add(race["name"], "circuit", circuit)
            add(race["name"].replace("Grand Prix", "GP"), "circuit", circuit)

    for slot, aliases in [("team", TEAM_ALIASES), ("circuit", CIRCUIT_ALIASES), ("driver", DRIVER_ALIASES)]:
        for alias, alias_id in aliases.items():
            if (slot, alias_id) in by_id:  # a small test table may not hold every alias
                phrases[alias] = (slot, [by_id[(slot, alias_id)]], alias)
    return phrases


def surname_phrases(tables):
    """Surnames alone: "hamilton" -> ("driver", [Lewis, Duncan], "Hamilton"). Common words are left out.

    A surname that is also another driver's first name means either of them: "lewis" -> [Jackie Lewis, Lewis
    Hamilton]. People call Lewis Hamilton "Lewis", so taking Jackie Lewis (1961-62) alone would be a guess;
    the year window then keeps whoever was racing ("Lewis" in 2020 is Lewis Hamilton)."""
    phrases = {}
    for row in tables["drivers"]:
        phrase = normalise(row["surname"])
        if phrase in COMMON_WORD_SURNAMES:
            continue
        if phrase not in phrases:
            phrases[phrase] = ("driver", [], row["surname"])
        phrases[phrase][1].append(row)
    for row in tables["drivers"]:
        phrase = normalise(row["forename"])
        if phrase in phrases and row not in phrases[phrase][1]:
            phrases[phrase][1].append(row)
    return phrases


def first_name_phrases(tables, message):
    """First names alone, for the words `message` writes with a capital letter after its first word: "What
    about Max?" -> ("driver", [Max Jean, Max de Terra, Max Chilton, Max Verstappen], "Max").

    The capital and the position keep everyday words out: first names such as Will, Mark or Bill are also
    ordinary words, which a question writes in lower case or as its opening word ("Will Leclerc finish ...?").
    Only one-word first names are read this way. A capitalised word followed by another one is part of a full
    name, so it is not read alone: "Will Power" is not in the graph, and must not become Will Stevens."""
    capitalised = set()
    words = list(re.finditer(r"[^\W\d_]+", message))  # runs of letters, accented ones included
    for index in range(1, len(words)):
        word = words[index].group(0)
        followed = index + 1 < len(words) and words[index + 1].group(0)[0].isupper() and \
            message[words[index].end():words[index + 1].start()].isspace()
        if word[0].isupper() and not followed:
            capitalised.add(normalise(word))
    phrases = {}
    for row in tables["drivers"]:
        phrase = normalise(row["forename"])
        if phrase in capitalised:
            if phrase not in phrases:
                phrases[phrase] = ("driver", [], row["forename"])
            phrases[phrase][1].append(row)
    return phrases


def take_phrases(text, phrases):
    """Find each phrase as whole words, longest first, and blank it out. Returns ([(position, entry)], text)."""
    found = []
    padded = " " + text + " "
    for phrase in sorted(phrases, key=len, reverse=True):
        target = " " + phrase + " "
        while target in padded:
            start = padded.index(target) + 1
            found.append((start, phrases[phrase]))
            padded = blank(padded, start, start + len(phrase))
    return found, padded[1:-1]


def find_names(text, tables, message=None):
    """Steps 3-5: every name in the text, in message order, as (slot, candidate rows, display text).
    Given the original `message`, a capitalised first name left over after full names and surnames counts
    too (first_name_phrases)."""
    found, text = take_phrases(text, name_phrases(tables))
    more, text = take_phrases(text, surname_phrases(tables))
    first = []
    if message is not None:
        first, text = take_phrases(text, first_name_phrases(tables, message))
    return [entry for position, entry in sorted(found + more + first, key=lambda pair: pair[0])]


def active_years(slot, row, circuit_years):
    """(first, last) year a driver or team raced, or a circuit held a Grand Prix."""
    if slot == "circuit":
        return circuit_years.get(row["id"], (None, None))
    return row["first"], row["last"]


def narrow(slot, rows, window, circuit_years):
    """The candidates active in the message's years (may be none)."""
    low, high = window
    kept = []
    for row in rows:
        first, last = active_years(slot, row, circuit_years)
        if first is not None and first <= high and last >= low:
            kept.append(row)
    return kept


def circuit_years_of(tables):
    """circuit id -> (first, last) year it held a Grand Prix, from the races table."""
    circuit_years = {}
    for row in tables["races"]:
        first, last = circuit_years.get(row["circuit_id"], (row["year"], row["year"]))
        circuit_years[row["circuit_id"]] = (min(first, row["year"]), max(last, row["year"]))
    return circuit_years


def year_window(entities):
    """The years the message is about, for narrowing candidates: (low, high)."""
    if "race" in entities:
        return entities["race"]["year"], entities["race"]["year"]
    if "season" in entities:
        return entities["season"], entities["season"]
    return entities.get("year_from", NO_YEARS[0]), entities.get("year_to", NO_YEARS[1])


def candidate(slot, row, circuit_years):
    first, last = active_years(slot, row, circuit_years)
    return {"id": row["id"], "name": row["name"], "years": str(first) + "-" + str(last)}


def drivers_wanted(needs, entities):
    """How many drivers the intent still needs: 0 when a team would do, or another alternative is already met
    (a race for qualifying_grid), else the most drivers any alternative asks for."""
    wanted = 0
    for alternative in needs:
        if "team" in alternative:
            return 0
        drivers = alternative.count("driver") + alternative.count("second driver")
        if drivers == 0 and all(slot in entities for slot in alternative):
            return 0
        wanted = max(wanted, drivers)
    return wanted


def teams_as_drivers(names, wanted, tables, window):
    """A team name that is also a surname ("Prost", "Hill", "Stewart") may mean the driver. In two passes:
    1. it is the driver when the team was not racing in the message's years but such a driver was
       ("Hill in 1996" is Damon Hill, not Embassy Hill of 1975);
    2. then, while the intent still needs a driver the message has not named, the remaining ones in message
       order, unless the team was racing then and no such driver was ("McLaren ... in 1989" stays the team).
    Else it stays the team."""
    surnames = surname_phrases(tables)

    def racing(slot, rows):
        return narrow(slot, rows, window, {}) != []

    result = list(names)
    for index, (slot, rows, text) in enumerate(result):
        phrase = normalise(text)
        if slot == "team" and phrase in surnames:
            if racing("driver", surnames[phrase][1]) and not racing("team", rows):
                result[index] = surnames[phrase]

    still_wanted = wanted - sum(1 for slot, rows, text in result if slot == "driver")
    for index, (slot, rows, text) in enumerate(result):
        phrase = normalise(text)
        if still_wanted > 0 and slot == "team" and phrase in surnames:
            if not (racing("team", rows) and not racing("driver", surnames[phrase][1])):
                result[index] = surnames[phrase]
                still_wanted -= 1
    return result


# Steps 6-7 --------------------------------------------------------------------------------------------------

def needs_of(intent):
    """The intent's needed slots as alternatives; nothing for "none", "unsure" or an unknown label."""
    if intent in INTENTS:
        return INTENTS[intent]["needs"]
    return []


def circuit_to_race(entities, ambiguous, tables):
    """Step 6: a circuit plus one season becomes that race (two races that year -> ambiguous)."""
    year = entities["season"]
    races = [race for race in tables["races"]
             if race["circuit_id"] == entities["circuit"]["id"] and race["year"] == year]
    if len(races) == 0:  # no race there that year (Monaco 2020): say so rather than ask for a race
        entities["no_race"] = entities["circuit"]["name"] + " " + str(year)
        return
    if len(races) == 1:
        entities["race"] = {"id": races[0]["id"], "name": races[0]["name"], "year": year}
    else:
        candidates = [{"id": race["id"], "name": race["name"], "years": str(year)} for race in races]
        ambiguous.append(("race", {"text": entities["circuit"]["name"] + " " + str(year),
                                   "candidates": candidates}))
    del entities["circuit"]
    del entities["season"]


def find_missing(needs, entities, ambiguous):
    """Step 7: [] when any alternative of `needs` is met; otherwise what to ask the user for."""
    slots = [slot for slot, item in ambiguous]
    present = set(slots)
    drivers = len(entities.get("drivers", [])) + slots.count("driver")
    if drivers >= 1:
        present.add("driver")
    if drivers >= 2:
        present.add("second driver")
    for key, slot in [("constructor", "team"), ("circuit", "circuit"), ("race", "race"), ("season", "season")]:
        if key in entities:
            present.add(slot)
    if "year_from" in entities and "year_to" in entities:
        present.add("season")
    if "no_race" in entities:  # the race was named but the data has none: nothing to ask for
        present.add("race")

    if len(needs) == 0:
        return []
    for alternative in needs:
        if all(slot in present for slot in alternative):
            return []
    if len(needs) == 1:
        return [slot for slot in needs[0] if slot not in present]
    return [" or ".join(alternative[0] for alternative in needs)]


# The two entry points -------------------------------------------------------------------------------------

def still_missing(entities, intent):
    """What to ask the user for, computed on the entities after the app has merged in the cached ones.

    extract_entities' "missing" looks at one message only: "And in 2020?" alone lacks a driver, but after the
    cached driver is merged in, nothing is missing. Ambiguous names are asked about separately.
    """
    return find_missing(needs_of(intent), entities, [])


def find_all(message, tables, first_names=False):
    """Steps 1-5 on one message: (race or None, the years dict, the names in message order, no_race or None).
    With first_names, a capitalised first name alone counts as a name too (the extractor uses it; the rule
    classifier's mentions() does not, so its labels do not change)."""
    text = normalise(message)
    race, text, no_race = match_race(text, tables)
    years = extract_years(text)
    del years["consumed"]
    if first_names:
        return race, years, find_names(text, tables, message), no_race
    return race, years, find_names(text, tables), no_race


def drove_for(rows, team_ids):
    """The drivers among `rows` who drove for one of the teams; all of `rows` when none did."""
    kept = [row for row in rows if set(row.get("teams", [])) & team_ids]
    return kept or rows


def extract_entities(message, intent, tables=None, context=None):
    """The entities `message` names, in Member 2's keys, plus "missing" and "ambiguous" (see the top).

    `context` is the conversation's entity cache, for a follow-up: when the message names no year, a shared name
    is narrowed by the cached race, season or range instead ("What about Verstappen?" after a 2023 question is
    Max). Nothing from it is copied into the result; the app merges the cache itself.

    A second team or circuit has no key of its own, so it is listed under "extra" ({"slot", "id", "name"}),
    only when there is one: "Ferrari and McLaren" -> constructor Ferrari, extra [McLaren]. The app says it
    cannot answer for both instead of dropping one."""
    if tables is None:
        tables = get_tables()
    race, years, names, no_race = find_all(message, tables, first_names=True)

    entities = dict(years)
    if race is not None:
        entities["race"] = race
    if no_race is not None:
        entities["no_race"] = no_race
    needs = needs_of(intent)
    window = year_window(entities)
    if window == NO_YEARS and context:
        window = year_window(context)
    names = teams_as_drivers(names, drivers_wanted(needs, entities), tables, window)
    circuit_years = circuit_years_of(tables)
    # A team named in the same message narrows a shared surname: "Hamilton ... at Mercedes" is Lewis.
    team_ids = set()
    for slot, rows, text in names:
        if slot == "team":
            team_ids.update(row["id"] for row in rows)

    ambiguous = []  # (slot, item) pairs; the slot is needed for "missing" but is not part of the output
    extra = []
    surnames = surname_phrases(tables)
    first_names = first_name_phrases(tables, message)
    for slot, rows, text in names:
        active = narrow(slot, rows, window, circuit_years)
        if slot == "driver" and team_ids:
            active = drove_for(active, team_ids)
        # A surname or first name alone whose drivers all raced in other years ("Alonso" in 1990): ask
        # instead of guessing. A full name is taken as written.
        one_name = normalise(text) in surnames or normalise(text) in first_names
        guessed = slot == "driver" and one_name and window != NO_YEARS and active == []
        rows = active or rows
        if len(rows) > 1 or guessed:
            ambiguous.append((slot, {"text": text,
                                     "candidates": [candidate(slot, row, circuit_years) for row in rows]}))
            continue
        value = {"id": rows[0]["id"], "name": rows[0]["name"]}
        if slot == "driver":
            entities.setdefault("drivers", [])
            if value not in entities["drivers"]:
                entities["drivers"].append(value)
        else:
            key = "constructor" if slot == "team" else "circuit"
            entities.setdefault(key, value)
            item = {"slot": slot, "id": value["id"], "name": value["name"]}
            if entities[key] != value and item not in extra:
                extra.append(item)

    needs_race = any("race" in alternative for alternative in needs)
    if needs_race and "circuit" in entities and "season" in entities and "race" not in entities:
        circuit_to_race(entities, ambiguous, tables)

    if len(extra) > 0:
        entities["extra"] = extra
    entities["missing"] = find_missing(needs, entities, ambiguous)
    entities["ambiguous"] = [item for slot, item in ambiguous]
    return entities


def words_without_names(message, tables=None):
    """The message's words once the race, the names and the years in it are taken out. Rule 12 of the rule
    classifier counts these, so a long name does not make a follow-up look long:
    "And at the 2021 British Grand Prix?" -> ["and", "at", "the"]."""
    if tables is None:
        tables = get_tables()
    race, text, no_race = match_race(normalise(message), tables)
    found, text = take_phrases(text, name_phrases(tables))
    more, text = take_phrases(text, surname_phrases(tables))
    return [word for word in text.split() if "#" not in word and re.fullmatch(YEAR, word) is None]


def mentions(message, tables=None):
    """Which kinds of entity the message names: a subset of {"driver", "team", "circuit", "race", "year"}.

    The rule classifier uses this ("a Grand Prix and a year" points to race_result, for example).
    """
    if tables is None:
        tables = get_tables()
    race, years, names, no_race = find_all(message, tables)
    entities = dict(years)
    if race is not None:
        entities["race"] = race
    names = teams_as_drivers(names, 0, tables, year_window(entities))  # "Prost in 1989" names a driver
    kinds = set()
    if race is not None:
        kinds.add("race")
    if len(years) > 0:
        kinds.add("year")
    for slot, rows, text in names:
        kinds.add(slot)
    return kinds
