"""entities.py - pulls the entities out of a user's message (brief 1.b).

extract_years(text) reads the season or range of years. Its output keys are the ones Member 2's retrieve()
reads: "season", "year_from", "year_to" (each only when the message names it), plus "consumed": the year
strings it used, so a year that belongs to a race ("the 2019 German Grand Prix") is not read twice.
"""
import re

# A year is a 4-digit 19xx or 20xx number standing on its own (not part of "20210" or "P2019").
YEAR = r"\b((?:19|20)\d\d)\b"

# One rule per way of writing years, tried in this order; the first that matches wins.
# Each rule: (pattern, the keys its years fill in, a shift added to them).
#   "before 2020" means up to 2019 (shift -1); "after 2015" means from 2016 (shift +1).
YEAR_RULES = [
    (re.compile(r"(?:between\s+)?" + YEAR + r"\s*(?:and|to|-|–)\s*" + YEAR, re.IGNORECASE),
     ["year_from", "year_to"], 0),
    (re.compile(r"\bbefore\s+" + YEAR, re.IGNORECASE), ["year_to"], -1),
    (re.compile(r"\b(?:until|up to|through)\s+" + YEAR, re.IGNORECASE), ["year_to"], 0),
    (re.compile(r"\b(?:since|from)\s+" + YEAR, re.IGNORECASE), ["year_from"], 0),
    (re.compile(r"\bafter\s+" + YEAR, re.IGNORECASE), ["year_from"], 1),
]


def extract_years(text):
    """{"year_to": 2019, "consumed": ["2020"]} for "... before 2020?"; {"consumed": []} when there is no year."""
    for pattern, keys, shift in YEAR_RULES:
        match = pattern.search(text)
        if match:
            years = sorted(int(year) for year in match.groups())  # "between 2021 and 2014" still runs forwards
            result = {}
            for key, year in zip(keys, years):
                result[key] = year + shift
            result["consumed"] = list(match.groups())
            return result

    # No wording around the years: two or more years make a range, one year is a season.
    found = re.findall(YEAR, text)
    if len(found) >= 2:
        years = [int(year) for year in found]
        return {"year_from": min(years), "year_to": max(years), "consumed": found}
    if len(found) == 1:
        return {"season": int(found[0]), "consumed": found}
    return {"consumed": []}
