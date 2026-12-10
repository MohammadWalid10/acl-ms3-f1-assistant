"""given.py - reads the pre-race details a chat message states, for the prediction form (brief 4.a, chat mode).

    read_given("Predict Norris at the 2024 Miami Grand Prix starting from P5") -> {"grid_pos": 5.0}

The driver and the race come from the entity extractor. This reads only values of the model's own features
that a fan is likely to type: the grid position, the qualifying position and a pit-lane start. Every pattern
needs a word such as "starts", "from", "grid" or "qualified" before the number, so a year such as 2024 is
never read as a position. Pole ("qualified on pole", "starts from pole") fills both positions unless the
message gives the other one. A value outside the feature's valid range (models/feature_specs.json) is dropped.
The result goes to prefill(driver_id, race_id, given), which marks these values as typed by the user.
"""
import re

from prediction.predict import load_specs

# A position: "5", "P5", "position 5" or "5th".
POSITION = r"(?:position\s+)?(?:p)?(\d{1,2})(?:st|nd|rd|th)?\b"
QUALIFIED_ON_POLE = r"\bqualif\w*\s+on\s+pole\b"
QUALIFYING = r"\bqualif\w*\s+(?:in\s+)?" + POSITION
STARTS_FROM_POLE = r"\b(?:start\w*\s+(?:from|on)|from)\s+pole\b"
GRID = r"\b(?:start\w*|from|grid)\s+(?:from\s+|on\s+)?(?:the\s+)?(?:grid\s+)?" + POSITION
PIT_LANE = r"\bpit[ -]?lane\b"


def first_number(pattern, message):
    """The number the pattern captures in the message, or None."""
    match = re.search(pattern, message, flags=re.IGNORECASE)
    if match is None:
        return None
    return float(match.group(1))


def read_given(message):
    """The feature values the message states, as {feature: value}; {} when it states none."""
    found = {}
    if re.search(QUALIFIED_ON_POLE, message, flags=re.IGNORECASE):
        found["quali_pos"] = 1.0
    else:
        number = first_number(QUALIFYING, message)
        if number is not None:
            found["quali_pos"] = number

    if re.search(STARTS_FROM_POLE, message, flags=re.IGNORECASE):
        found["grid_pos"] = 1.0
    else:
        number = first_number(GRID, message)
        if number is not None:
            found["grid_pos"] = number

    # Pole is both places unless the message states the other one ("qualified on pole but starts 6th"), or a
    # pit-lane start, which puts the grid place at the back (prefill).
    pit_lane = re.search(PIT_LANE, message, flags=re.IGNORECASE) is not None
    if found.get("quali_pos") == 1.0 and "grid_pos" not in found and not pit_lane:
        found["grid_pos"] = 1.0
    if found.get("grid_pos") == 1.0 and "quali_pos" not in found:
        found["quali_pos"] = 1.0

    if pit_lane:
        found["pit_lane_start"] = 1.0  # prefill puts the grid place at the back of the field

    # Keep only values the form would accept: the model never saw values outside these ranges.
    specs = load_specs()
    valid = {}
    for feature, value in found.items():
        if specs[feature]["min"] <= value <= specs[feature]["max"]:
            valid[feature] = value
    return valid
