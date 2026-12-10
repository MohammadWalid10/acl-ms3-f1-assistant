"""names.py - the names the entity extractor matches a message against (brief 1.b).

Four tables are read once from the graph: drivers and constructors (with the first and last year they raced,
used to settle shared names; each driver also lists the ids of the teams he drove for), circuits and races.
Names are compared after normalise(), so "Pérez's", "perez" and "PEREZ" all match.

The alias tables add the everyday names the graph does not hold ("redbull", "interlagos", "checo"). Keys are
already normalised; values are graph ids.
"""
import re
import unicodedata

from retrieval.retrieve import run_query

DRIVERS_QUERY = """
MATCH (d:Driver)
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(result:Result)-[:FOR_RACE]->(race:Race)
OPTIONAL MATCH (result)-[:FOR_CONSTRUCTOR]->(team:Constructor)
RETURN d.driverId AS id, d.forename + ' ' + d.surname AS name, d.forename AS forename,
       d.surname AS surname, min(race.year) AS first, max(race.year) AS last,
       collect(DISTINCT team.constructorId) AS teams
ORDER BY id
"""

CONSTRUCTORS_QUERY = """
MATCH (c:Constructor)
OPTIONAL MATCH (c)<-[:FOR_CONSTRUCTOR]-(:Result)-[:FOR_RACE]->(race:Race)
RETURN c.constructorId AS id, c.constructor_name AS name, c.constructorRef AS ref,
       min(race.year) AS first, max(race.year) AS last
ORDER BY id
"""

CIRCUITS_QUERY = """
MATCH (c:Circuit)
RETURN c.circuitId AS id, c.circuit_name AS name, c.circuit_loc AS city, c.circuit_country AS country,
       c.circuitRef AS ref
ORDER BY id
"""

RACES_QUERY = """
MATCH (race:Race)-[:AT_CIRCUIT]->(circuit:Circuit)
RETURN race.raceId AS id, race.name AS name, race.year AS year, circuit.circuitId AS circuit_id
ORDER BY id
"""

TEAM_ALIASES = {
    "redbull": 9, "red bull racing": 9,
    "mercedes amg": 131, "merc": 131, "amg": 131,
    "scuderia ferrari": 6,
    "alpine": 214,
    "haas": 210,
    "racing bulls": 215, "visa cash app rb": 215,
    "kick sauber": 15,
}

CIRCUIT_ALIASES = {
    "spa": 13, "spa francorchamps": 13,
    "interlagos": 18,
    "cota": 69,
    "yas marina": 24,
    "losail": 78,
    "monaco": 6, "monte carlo": 6,
    # The city "Barcelona" would otherwise match two old street circuits as well (Montjuïc, Pedralbes).
    "barcelona": 4, "catalunya": 4,
}

DRIVER_ALIASES = {
    "checo": 815,  # Sergio Pérez
}

# Letters NFKD does not split into a plain letter and an accent ("Tom Belsø" is in the graph).
LETTERS_WITHOUT_ACCENT = str.maketrans({"ø": "o", "æ": "ae", "ß": "ss", "ł": "l", "đ": "d"})

# The tables, once get_tables() has loaded them.
TABLES = None


def normalise(text):
    """Lower-case, accents removed, every run of other characters turned into one space: "Pérez's" -> "perez s"."""
    # NFKD splits "é" into "e" plus a separate accent mark, which is then dropped.
    decomposed = unicodedata.normalize("NFKD", text.lower()).translate(LETTERS_WITHOUT_ACCENT)
    no_accents = "".join(char for char in decomposed if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", " ", no_accents).strip()


def load_tables(run=run_query):
    """Read the four name tables from the graph: {"drivers": [...], "constructors": [...], ...}."""
    return {
        "drivers": run(DRIVERS_QUERY, {}),
        "constructors": run(CONSTRUCTORS_QUERY, {}),
        "circuits": run(CIRCUITS_QUERY, {}),
        "races": run(RACES_QUERY, {}),
    }


def get_tables(run=run_query):
    """The name tables, read from the graph on the first call and reused after that."""
    global TABLES
    if TABLES is None:
        TABLES = load_tables(run)
    return TABLES
