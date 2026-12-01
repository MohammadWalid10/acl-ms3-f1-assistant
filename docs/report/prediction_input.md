# Prediction input design (brief section 4.a, manual mode)

The podium model expects the 19 pre-race features of Milestone 1. This page fixes, for each one, the input
type, the valid range and why, and how the form guides the user. The labels, units, help texts, limits and
defaults are stored in `models/feature_specs.json`; the form reads them from there, so the form, the
explanation and this page always use the same names.

## How the ranges were chosen

**Each valid range is the range observed in the pre-race table** (`data/prerace_features.csv`: 8,939
starters, 2003-2024). We checked it with pandas: every minimum and maximum in `feature_specs.json` equals the
observed one. There are two reasons:

1. **The model has never seen values outside this range.** A logistic regression still returns a number
   for any input. Outside the training range that number is an extrapolation with no data behind it, so we
   refuse the input instead of showing it as a prediction.
2. **Most limits are also real limits**:
   - shares and rates are fractions from 0 to 1;
   - flags are 0 or 1;
   - qualifying and grid places run from 1 to the largest field in the data (24);
   - the qualifying gap is capped at 7%, as in MS1, because of the 107% rule.

**Default (gray) value** = the training median. MS1 fills a blank feature with the same value before
scoring, so a default never changes how the model treats a missing input. In chat mode, the driver's own
pre-race value for that race replaces the median when the race is in the table. It is still shown in gray,
because the user did not type it.

## The 19 inputs

| Feature | Label on the form | Input type | Unit | Valid range | Why this range | Default |
|---|---|---|---|---|---|---|
| `grid_pos` | Grid position | whole number, step 1 | grid place | 1 - 24 | largest grid in 2003-2024 is 24; a pit-lane start counts as the back of the field | 11 |
| `pit_lane_start` | Pit-lane start | yes/no switch | flag | 0 or 1 | flag | 0 |
| `quali_pos` | Qualifying position | whole number, step 1 | place | 1 - 24 | as grid position | 11 |
| `quali_gap_pct` | Gap to the fastest qualifier | number, 2 decimals | % | 0.00 - 7.00 | MS1 caps the gap at 7% (107% rule); 290 rows sit at the cap | 1.81 |
| `drv_points_share` | Driver points share | number, 2 decimals | fraction | 0 - 1 | points / leader's points; 1 = leading | 0.12 |
| `drv_champ_pos` | Driver championship position | whole number | place | 1 - 28 | most drivers classified in one season in the data | 11 |
| `team_points_share` | Team points share | number, 2 decimals | fraction | 0 - 1 | points / leading team's points | 0.14 |
| `team_champ_pos` | Team championship position | whole number | place | 1 - 12 | most teams in one season in the data | 6 |
| `first_race_of_season` | First race of the season | yes/no switch | flag | 0 or 1 | 1 only at round 1 (455 rows) | 0 |
| `drv_form_podium_rate` | Driver podium rate, last 10 races | number, 2 decimals | fraction | 0 - 1 | a share of races | 0.00 |
| `drv_form_avg_finish` | Driver average finish, last 10 races | number, 1 decimal | place | 1 - 24 | an average of finishing places | 11.4 |
| `drv_form_dnf_rate` | Driver retirement rate, last 10 races | number, 2 decimals | fraction | 0 - 1 | a share of races | 0.20 |
| `is_rookie` | Rookie (first race) | yes/no switch | flag | 0 or 1 | flag | 0 |
| `team_form_podiums_per_race` | Team podiums per race, last 10 races | number, 2 decimals | podiums per race | 0 - 2 | a team runs two cars | 0.00 |
| `team_form_avg_best_finish` | Team average best finish, last 10 races | number, 1 decimal | place | 1 - 20 | observed range of the team's best car | 8.7 |
| `team_form_dnf_rate` | Team retirement rate, last 10 races | number, 2 decimals | fraction | 0 - 1 | share of the team's cars | 0.20 |
| `career_starts` | Career starts | whole number | races | 0 - 402 | 402 = the most starts before a race in the data | 71 |
| `circuit_podium_rate` | Podium rate at this circuit | number, 2 decimals | fraction | 0 - 1 | a share of earlier visits | 0.00 |
| `first_visit_circuit` | First visit to this circuit | yes/no switch | flag | 0 or 1 | flag | 0 |

The help text for each field is the `help` entry in `models/feature_specs.json`. Example for `grid_pos`:
"Starting position; a pit-lane start counts as the back of the field."

## Rules for the form (built by Member 4)

- **Refuse, with a message, and return no probability** when a value is empty, outside its range, or not a
  whole number for a whole-number field. `prediction.predict.input_problems(values)` returns these messages
  (e.g. "Grid position must be from 1 to 24.", "Career starts must be a whole number."), and
  `prediction.predict.predict` refuses the same rows itself (`ValueError`), so no probability can come from
  an invalid row.
- **Shown limits:** each field shows its unit and range next to the label, and the number inputs use the
  range as their minimum and maximum, so the user sees the limits before typing.
- **Consistency hints, shown as help text but not enforced.** The data always follows these rules, but MS1's
  model does not need them to score a row:
  - a pit-lane start goes with a grid place at the back (in the data: 18 to 24);
  - a rookie has 0 career starts and a first visit to the circuit (all 89 rookie rows);
  - the first race of the season uses last season's final standings.
- **The form shows the training medians as gray defaults.** A user who changes nothing gets the
  "median driver": in MS1 terms, an average midfield starter.
