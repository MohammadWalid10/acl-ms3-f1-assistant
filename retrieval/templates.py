"""templates.py - the library of parameterised Cypher templates (brief section 2.b).

Every template is one fixed string. User text never goes into it: the only values that change are the
$parameters, which the Neo4j driver sends separately from the query text. The Milestone 2 graph is read
as it is (no new labels, relationships or properties), with its relationship directions:
    (Result|Qualifying|PitStop)-[:FOR_RACE]->(Race)      (Result|Qualifying|PitStop)-[:BY_DRIVER]->(Driver)
    (Result|Qualifying)-[:FOR_CONSTRUCTOR]->(Constructor)  (Result)-[:HAS_STATUS]->(Status)
    (Race)-[:AT_CIRCUIT]->(Circuit)                        (Race)-[:IN_SEASON]->(Season)

Each entry of TEMPLATES is a plain dict:
    intent        the question type it answers
    needs         parameters that must be present for the template to run
    optional      parameters that narrow it; None switches that filter off ($x IS NULL OR ...)
    hops          relationships in its longest chain (brief 2.a asks for 2 or more in at least 3 types)
    cypher        the query; it returns named columns and ends with LIMIT or an aggregation
    graph_cypher  None, or a second query that returns the nodes and edges to draw (brief 5.3)
    scope         what the figures cover and exclude, for the answer prompt

Conventions shared by all templates (the same as Milestone 2's queries):
- starts leave out 'Did not qualify', 'Did not prequalify' and 'Withdrew', and are counted with
  count(DISTINCT race) because 1950s shared drives give two results in one race; for the same reason a
  driver's wins and podiums are counted once per race (count(DISTINCT CASE WHEN ... THEN race END));
- classified = 'Finished' or '+n Laps'; finishing order uses positionOrder (position is missing when a
  car is not classified); podium = positionOrder 1 to 3;
- ratios use toFloat(...) / count(...), because integer / integer is integer division in Cypher;
- every ORDER BY ends with a unique key (a name, an id, or a finishing or qualifying position within one
  race), so the same parameters always give the same rows;
- every aggregation is grouped by an entity, so a question with no data returns no rows (not a row of zeros).
"""

# Every parameter a template may use. retrieve.to_params fills all of them, with None when absent.
PARAMETERS = ["driver_id", "driver_2_id", "constructor_id", "circuit_id", "race_id", "season", "year_from", "year_to"]

TEMPLATES = {}

# ---------------------------------------------------------------- driver performance
TEMPLATES["driver_record"] = {
    "intent": "driver_performance",
    "needs": ["driver_id"],
    "optional": ["year_from", "year_to", "circuit_id"],
    "hops": 3,  # Driver <- Result -> Race -> Circuit
    "cypher": """
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
  AND ($circuit_id IS NULL OR c.circuitId = $circuit_id)
MATCH (r)-[:HAS_STATUS]->(s:Status)
WHERE NOT s.status IN ['Did not qualify', 'Did not prequalify', 'Withdrew']
RETURN d.forename + ' ' + d.surname AS driver,
       count(DISTINCT race) AS starts,
       count(DISTINCT CASE WHEN r.position = 1 THEN race END) AS wins,
       count(DISTINCT CASE WHEN r.positionOrder <= 3 THEN race END) AS podiums,
       sum(r.points) AS points,
       round(toFloat(sum(r.positionOrder)) / count(r), 2) AS average_finish,
       min(r.positionOrder) AS best_finish,
       min(race.year) AS first_year,
       max(race.year) AS last_year
""",
    "graph_cypher": None,
    "scope": "Grand Prix results 1950-2024 (sprint races are not in the graph). Starts leave out "
             "'Did not qualify', 'Did not prequalify' and 'Withdrew'. Points are Grand Prix points only. "
             "A podium is a finish in the top 3.",
}

# ---------------------------------------------------------------- constructor performance
TEMPLATES["constructor_record"] = {
    "intent": "constructor_performance",
    "needs": ["constructor_id"],
    "optional": ["year_from", "year_to"],
    "hops": 2,  # Constructor <- Result -> Race, Result -> Status
    "cypher": """
MATCH (c:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(race:Race)
WHERE ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
MATCH (r)-[:HAS_STATUS]->(s:Status)
WITH c, race, r, (s.status = 'Finished' OR s.status STARTS WITH '+') AS classified
RETURN c.constructor_name AS constructor,
       count(DISTINCT race) AS races,
       count(r) AS entries,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       sum(r.points) AS points,
       sum(CASE WHEN classified THEN 1 ELSE 0 END) AS classified_entries,
       round(toFloat(sum(CASE WHEN classified THEN 1 ELSE 0 END)) / count(r), 3) AS reliability,
       min(race.year) AS first_year,
       max(race.year) AS last_year
""",
    "graph_cypher": None,
    "scope": "Grand Prix entries 1950-2024 (no sprints). Reliability is the share of entries that were "
             "classified ('Finished' or '+n Laps'), counting every entry as Milestone 2's query 2 did, so a "
             "rare entry that did not start counts as not classified. Points are the sum of the team's Grand Prix points, not "
             "the official constructors' standings. Renamed teams are separate constructors "
             "(e.g. Racing Point and Aston Martin).",
}

# ---------------------------------------------------------------- head-to-head
TEMPLATES["teammate_head_to_head"] = {
    "intent": "head_to_head",
    "needs": ["driver_id", "driver_2_id"],
    "optional": ["constructor_id", "year_from", "year_to"],
    "hops": 4,  # Driver <- Result -> Race <- Result -> Driver, both Results -> Constructor
    "cypher": """
MATCH (d1:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(race:Race)<-[:FOR_RACE]-(r2:Result)-[:BY_DRIVER]->(d2:Driver {driverId: $driver_2_id})
MATCH (r1)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(r2)
WHERE ($constructor_id IS NULL OR c.constructorId = $constructor_id)
  AND ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
OPTIONAL MATCH (d1)<-[:BY_DRIVER]-(q1:Qualifying)-[:FOR_RACE]->(race)
OPTIONAL MATCH (d2)<-[:BY_DRIVER]-(q2:Qualifying)-[:FOR_RACE]->(race)
RETURN d1.forename + ' ' + d1.surname AS driver_1,
       d2.forename + ' ' + d2.surname AS driver_2,
       c.constructor_name AS constructor,
       count(DISTINCT race) AS shared_races,
       sum(CASE WHEN r1.positionOrder < r2.positionOrder THEN 1 ELSE 0 END) AS driver_1_finished_ahead,
       sum(CASE WHEN r2.positionOrder < r1.positionOrder THEN 1 ELSE 0 END) AS driver_2_finished_ahead,
       sum(r1.points) AS driver_1_points,
       sum(r2.points) AS driver_2_points,
       sum(CASE WHEN q1.position < q2.position THEN 1 ELSE 0 END) AS driver_1_qualified_ahead,
       sum(CASE WHEN q2.position < q1.position THEN 1 ELSE 0 END) AS driver_2_qualified_ahead,
       min(race.year) AS first_year,
       max(race.year) AS last_year
ORDER BY shared_races DESC, constructor ASC
LIMIT 10
""",
    "graph_cypher": None,
    "scope": "Only races where both drivers drove for the same team (Grand Prix results 1950-2024). "
             "'Finished ahead' compares the classification order. Qualifying is compared only from 1994, "
             "when the graph's qualifying data starts.",
}

# ---------------------------------------------------------------- race and circuit facts
TEMPLATES["race_classification"] = {
    "intent": "race_result",
    "needs": ["race_id"],
    "optional": [],
    "hops": 2,  # Race <- Result -> Driver (and -> Constructor, -> Status)
    "cypher": """
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE r.positionOrder <= 10 OR r.rank = 1
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (r)-[:HAS_STATUS]->(s:Status)
RETURN race.year + ' ' + race.name AS race,
       r.positionOrder AS finish,
       d.forename + ' ' + d.surname AS driver,
       c.constructor_name AS constructor,
       r.grid AS grid,
       r.points AS points,
       s.status AS status,
       coalesce(r.rank = 1, false) AS fastest_lap,
       CASE WHEN r.rank = 1 THEN r.fastestLapTime END AS fastest_lap_time
ORDER BY finish ASC
LIMIT 11
""",
    # The podium as a subgraph: the race, its circuit and season, and the top 3 results with driver and team.
    "graph_cypher": """
MATCH (race:Race {raceId: $race_id})<-[fr:FOR_RACE]-(r:Result)-[bd:BY_DRIVER]->(d:Driver)
WHERE r.positionOrder <= 3
MATCH (r)-[fc:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (race)-[ac:AT_CIRCUIT]->(circuit:Circuit)
MATCH (race)-[ins:IN_SEASON]->(season:Season)
RETURN race, fr, r, bd, d, fc, c, ac, circuit, ins, season
LIMIT 3
""",
    "scope": "The top 10 of the Grand Prix classification, plus the fastest-lap holder. Fastest laps are "
             "recorded from 2004. Sprint races are not in the graph.",
}

TEMPLATES["circuit_facts"] = {
    "intent": "circuit_info",
    "needs": ["circuit_id"],
    "optional": ["year_from", "year_to"],
    "hops": 3,  # Circuit <- Race <- Result -> Driver
    "cypher": """
MATCH (c:Circuit {circuitId: $circuit_id})<-[:AT_CIRCUIT]-(race:Race)
WHERE ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
WITH c, count(race) AS grands_prix, min(race.year) AS first_year, max(race.year) AS last_year, collect(race) AS races
UNWIND races AS race
MATCH (race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE r.position = 1
WITH c, grands_prix, first_year, last_year, d, count(DISTINCT race) AS wins
ORDER BY wins DESC, d.surname ASC, d.forename ASC
WITH c, grands_prix, first_year, last_year, collect(d.forename + ' ' + d.surname + ' (' + toString(wins) + ')') AS winners
RETURN c.circuit_name AS circuit,
       c.circuit_loc AS location,
       c.circuit_country AS country,
       grands_prix,
       first_year,
       last_year,
       winners[0..5] AS most_wins
LIMIT 1
""",
    "graph_cypher": None,
    "scope": "Grands Prix held at this circuit, 1950-2024. 'most_wins' lists the 5 drivers with the most "
             "Grand Prix wins there (wins in brackets; equal counts in surname order).",
}

# ---------------------------------------------------------------- qualifying and grid
TEMPLATES["race_grid"] = {
    "intent": "qualifying_grid",
    "needs": ["race_id"],
    "optional": ["driver_id"],
    "hops": 4,  # Race <- Qualifying -> Driver <- Result -> Race
    # Small parts, one per question: the qualifying top 3 (the grid's top 3 before 1994, when there is no
    # qualifying data), the 3 biggest gains, and the asked driver.
    "cypher": """
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d:Driver)
WHERE q.position <= 3
OPTIONAL MATCH (race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d)
RETURN 'qualifying top 3' AS fact,
       d.forename + ' ' + d.surname AS driver,
       q.position AS qualifying_position,
       r.grid AS grid,
       r.positionOrder AS finish,
       null AS places_gained
ORDER BY qualifying_position ASC
LIMIT 3
UNION ALL
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE r.grid >= 1 AND r.grid <= 3 AND NOT EXISTS { (race)<-[:FOR_RACE]-(:Qualifying) }
RETURN 'grid top 3' AS fact,
       d.forename + ' ' + d.surname AS driver,
       null AS qualifying_position,
       r.grid AS grid,
       r.positionOrder AS finish,
       null AS places_gained
ORDER BY grid ASC
LIMIT 3
UNION ALL
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:HAS_STATUS]->(s:Status)
WHERE r.grid > 0 AND (s.status = 'Finished' OR s.status STARTS WITH '+')
OPTIONAL MATCH (race)<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d)
RETURN 'most places gained' AS fact,
       d.forename + ' ' + d.surname AS driver,
       q.position AS qualifying_position,
       r.grid AS grid,
       r.positionOrder AS finish,
       r.grid - r.positionOrder AS places_gained
ORDER BY places_gained DESC, finish ASC
LIMIT 3
UNION ALL
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id})
OPTIONAL MATCH (race)<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d)
RETURN 'asked driver' AS fact,
       d.forename + ' ' + d.surname AS driver,
       q.position AS qualifying_position,
       r.grid AS grid,
       r.positionOrder AS finish,
       r.grid - r.positionOrder AS places_gained
LIMIT 1
""",
    "graph_cypher": None,
    "scope": "Qualifying order is recorded from 1994; before that the rows give the grid's top 3. Places "
             "gained = grid position minus finishing position, for classified finishers who did not start "
             "from the pit lane. On 2021-2024 sprint "
             "weekends the grid can come from the sprint, which is not in the graph.",
}

TEMPLATES["driver_qualifying"] = {
    "intent": "qualifying_grid",
    "needs": ["driver_id"],
    "optional": ["year_from", "year_to"],
    "hops": 2,  # Driver <- Result -> Race, and Driver <- Qualifying -> Race
    # The grid comes from the results, which cover every year; qualifying sessions start in 1994, so they are
    # counted separately (a driver with no qualifying data still gets his poles).
    "cypher": """
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(race:Race)
WHERE ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
WITH d, sum(CASE WHEN r.grid = 1 THEN 1 ELSE 0 END) AS started_from_pole,
     min(race.year) AS first_year, max(race.year) AS last_year
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(qrace:Race)
WHERE ($year_from IS NULL OR qrace.year >= $year_from)
  AND ($year_to IS NULL OR qrace.year <= $year_to)
RETURN d.forename + ' ' + d.surname AS driver,
       count(q) AS qualifying_sessions,
       sum(CASE WHEN q.position = 1 THEN 1 ELSE 0 END) AS fastest_in_qualifying,
       started_from_pole,
       sum(CASE WHEN q.position <= 2 THEN 1 ELSE 0 END) AS qualified_on_front_row,
       sum(CASE WHEN q.q3 IS NOT NULL THEN 1 ELSE 0 END) AS q3_appearances,
       CASE WHEN count(q) = 0 THEN null ELSE round(toFloat(sum(q.position)) / count(q), 2) END
           AS average_qualifying_position,
       first_year,
       last_year
""",
    "graph_cypher": None,
    "scope": "Qualifying sessions recorded from 1994 (before that, only the starting grid: "
             "'started_from_pole' covers every year); Q3 lap times from 2006 (a Q3 appearance = a Q3 time "
             "is recorded). 'fastest_in_qualifying' is qualifying position 1; 'started_from_pole' is grid "
             "position 1. They differ when a grid penalty moves the fastest qualifier back.",
}

# ---------------------------------------------------------------- pit stops
TEMPLATES["race_pit_stops"] = {
    "intent": "pit_stops",
    "needs": ["race_id"],
    "optional": ["driver_id", "constructor_id"],
    "hops": 3,  # Race <- PitStop -> Driver <- Result -> Constructor
    # Count the starters, then each driver's stops and his team in this race; collect them once to work out the
    # race's average, then keep one row per driver (only the asked driver or team when one is given, so the
    # average stays the race's).
    "cypher": """
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result)-[:HAS_STATUS]->(s:Status)
WHERE NOT s.status IN ['Did not qualify', 'Did not prequalify', 'Withdrew']
WITH race, count(r) AS starters
MATCH (race)<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE p.milliseconds < 120000
WITH race, starters, d, count(p) AS stops, min(p.milliseconds) AS fastest_ms, collect(p.lap) AS laps
OPTIONAL MATCH (race)<-[:FOR_RACE]-(dr:Result)-[:BY_DRIVER]->(d), (dr)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH race, starters, d, stops, fastest_ms, laps, head(collect(c)) AS team
WITH race, starters, sum(stops) AS total_stops,
     collect({driver_id: d.driverId, driver: d.forename + ' ' + d.surname, team_id: team.constructorId,
              team: team.constructor_name, stops: stops, fastest_ms: fastest_ms, laps: laps}) AS per_driver
UNWIND per_driver AS row
WITH race, starters, total_stops, row
WHERE ($driver_id IS NULL OR row.driver_id = $driver_id)
  AND ($constructor_id IS NULL OR row.team_id = $constructor_id)
RETURN race.year + ' ' + race.name AS race,
       row.driver AS driver,
       row.team AS constructor,
       row.stops AS stops,
       row.laps AS stop_laps,
       round(row.fastest_ms / 1000.0, 3) AS fastest_pit_lane_time_s,
       round(toFloat(total_stops) / starters, 2) AS average_stops_per_starter
ORDER BY fastest_pit_lane_time_s ASC, driver ASC
LIMIT 25
""",
    "graph_cypher": None,
    "scope": "Pit stops are recorded from 2011. Times are pit-lane times (pit entry to pit exit), not the "
             "time the car stood still. Stops of 120 s or more (red-flag stoppages) are left out. Rows are "
             "ordered by each driver's fastest stop, so the first row holds the race's fastest stop. "
             "average_stops_per_starter is the whole race's stops divided by its starters.",
}

TEMPLATES["team_pit_stops"] = {
    "intent": "pit_stops",
    "needs": ["constructor_id"],
    "optional": ["year_from", "year_to"],
    "hops": 4,  # Constructor <- Result -> Driver <- PitStop -> Race
    "cypher": """
MATCH (c:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(race:Race)
WHERE ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
MATCH (r)-[:BY_DRIVER]->(d:Driver)<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(race)
WHERE p.milliseconds < 120000
RETURN c.constructor_name AS constructor,
       count(DISTINCT race) AS races_with_stops,
       count(p) AS stops,
       round(toFloat(sum(p.milliseconds)) / count(p) / 1000.0, 3) AS average_pit_lane_time_s,
       round(min(p.milliseconds) / 1000.0, 3) AS fastest_pit_lane_time_s,
       min(race.year) AS first_year,
       max(race.year) AS last_year
""",
    "graph_cypher": None,
    "scope": "Pit stops are recorded from 2011. A team's stops are its drivers' stops in the races they "
             "drove for it. Times are pit-lane times (pit entry to exit), not the time the car stood still. "
             "Stops of 120 s or more (red-flag stoppages) are left out.",
}

# ---------------------------------------------------------------- season and history
TEMPLATES["season_summary"] = {
    "intent": "season_history",
    "needs": ["season"],
    "optional": [],
    "hops": 3,  # Season <- Race <- Result -> Driver
    "cypher": """
MATCH (s:Season {year: $season})<-[:IN_SEASON]-(race:Race)
WITH s, count(race) AS races
MATCH (s)<-[:IN_SEASON]-(:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WITH s, races, d, sum(r.points) AS points, sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins
ORDER BY points DESC, wins DESC, d.surname ASC, d.forename ASC
WITH s, races, count(d) AS drivers, sum(CASE WHEN wins > 0 THEN 1 ELSE 0 END) AS different_winners,
     collect(d.forename + ' ' + d.surname + ': ' + toString(points) + ' points, ' + toString(wins) + ' wins') AS by_points
RETURN s.year AS season,
       races,
       drivers,
       different_winners,
       by_points[0..3] AS top_three_by_points
LIMIT 1
""",
    "graph_cypher": None,
    "scope": "Grand Prix results only. 'drivers' counts every driver with a result that season. Points are "
             "summed Grand Prix points (no sprint points, no old dropped-score rules), so the order is not "
             "always the official championship standings.",
}

TEMPLATES["team_changes"] = {
    "intent": "season_history",
    "needs": ["year_from", "year_to"],
    "optional": [],
    "hops": 3,  # Driver <- Result -> Race -> Season, Result -> Constructor
    # Milestone 2's query 5 with the two seasons as parameters: each driver's main team (most entries) per season.
    "cypher": """
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year IN [$year_from, $year_to]
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH d, s.year AS year, c, count(r) AS entries
ORDER BY entries DESC, c.constructorId ASC
WITH d, year, collect(c)[0] AS main_team
WITH d, collect(CASE WHEN year = $year_from THEN main_team END)[0] AS first_team,
        collect(CASE WHEN year = $year_to THEN main_team END)[0] AS second_team
WHERE first_team IS NOT NULL AND second_team IS NOT NULL AND first_team <> second_team
// A renamed team is a separate constructor in the graph. If the first team has no entry in the second season
// and the second team had none in the first, it is the same team under a new name, not a change of team.
WITH d, first_team, second_team,
     EXISTS { (first_team)<-[:FOR_CONSTRUCTOR]-(:Result)-[:FOR_RACE]->(:Race {year: $year_to}) } AS first_team_continues,
     EXISTS { (second_team)<-[:FOR_CONSTRUCTOR]-(:Result)-[:FOR_RACE]->(:Race {year: $year_from}) } AS second_team_existed
WITH d.forename + ' ' + d.surname + ' (' + first_team.constructor_name + ' to ' + second_team.constructor_name + ')' AS move,
     (NOT first_team_continues AND NOT second_team_existed) AS renamed
ORDER BY move ASC
RETURN $year_from AS first_season,
       $year_to AS second_season,
       sum(CASE WHEN renamed THEN 0 ELSE 1 END) AS drivers_changed,
       collect(CASE WHEN NOT renamed THEN move END) AS changes,
       collect(CASE WHEN renamed THEN move END) AS renamed_team_only
""",
    "graph_cypher": None,
    "scope": "Drivers with a Grand Prix result in both seasons whose main team (most entries) differs. A move "
             "between a team that stopped and a team that started at the same time is a renamed team (e.g. "
             "Racing Point to Aston Martin): it is listed under renamed_team_only and not counted as a change.",
}

# ---------------------------------------------------------------- retirements (the extra intent)
TEMPLATES["driver_retirements"] = {
    "intent": "retirements",
    "needs": ["driver_id"],
    "optional": ["year_from", "year_to"],
    "hops": 2,  # Driver <- Result -> Race, Result -> Status
    # Group by status first, so a driver with no retirement still gets a row (retirements 0) instead of no data.
    "cypher": """
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(race:Race)
WHERE ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
MATCH (r)-[:HAS_STATUS]->(s:Status)
WHERE NOT s.status IN ['Did not qualify', 'Did not prequalify', 'Withdrew']
WITH d, s.status AS status, (s.status = 'Finished' OR s.status STARTS WITH '+') AS classified, count(r) AS times
ORDER BY times DESC, status ASC
WITH d, sum(times) AS starts,
     sum(CASE WHEN classified THEN 0 ELSE times END) AS not_classified,
     collect(CASE WHEN NOT classified THEN status + ' (' + toString(times) + ')' END) AS reasons
RETURN d.forename + ' ' + d.surname AS driver,
       starts,
       not_classified,
       reasons[0..10] AS most_common_reasons
LIMIT 1
""",
    "graph_cypher": None,
    "scope": "Grand Prix starts 1950-2024. 'not_classified' counts starts that ended without a "
             "classification (any status other than 'Finished' or '+n Laps'), which includes accidents and "
             "disqualifications as well as car failures. Up to 10 reasons, most frequent first.",
}

TEMPLATES["constructor_retirements"] = {
    "intent": "retirements",
    "needs": ["constructor_id"],
    "optional": ["year_from", "year_to"],
    "hops": 2,  # Constructor <- Result -> Race, Result -> Status
    "cypher": """
MATCH (c:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(race:Race)
WHERE ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
MATCH (r)-[:HAS_STATUS]->(s:Status)
WHERE NOT s.status IN ['Did not qualify', 'Did not prequalify', 'Withdrew']
WITH c, s.status AS status, (s.status = 'Finished' OR s.status STARTS WITH '+') AS classified, count(r) AS times
ORDER BY times DESC, status ASC
WITH c, sum(times) AS starts,
     sum(CASE WHEN classified THEN 0 ELSE times END) AS not_classified,
     collect(CASE WHEN NOT classified THEN status + ' (' + toString(times) + ')' END) AS reasons
RETURN c.constructor_name AS constructor,
       starts,
       not_classified,
       reasons[0..10] AS most_common_reasons
LIMIT 1
""",
    "graph_cypher": None,
    "scope": "The team's Grand Prix starts (one per car) 1950-2024; entries that did not start are left "
             "out here, unlike the reliability figure. 'not_classified' counts starts that ended without a "
             "classification (any status other than 'Finished' or '+n Laps'), including "
             "accidents and disqualifications. Up to 10 reasons, most frequent first.",
}

# ---------------------------------------------------------------- pre-race facts for the podium explanation
# Brief 4.c: graph facts for an explanation come only from races strictly before the predicted race.
# The date filter is inside each query (race.date < target.date), so no caller can forget it.
TEMPLATES["driver_circuit_before"] = {
    "intent": "podium_prediction",
    "needs": ["driver_id", "race_id"],
    "optional": [],
    "hops": 3,  # Driver <- Result -> Race -> Circuit
    "cypher": """
MATCH (target:Race {raceId: $race_id})-[:AT_CIRCUIT]->(c:Circuit)
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(c)
WHERE race.date < target.date
MATCH (r)-[:HAS_STATUS]->(s:Status)
WHERE NOT s.status IN ['Did not qualify', 'Did not prequalify', 'Withdrew']
RETURN d.forename + ' ' + d.surname AS driver,
       c.circuit_name AS circuit,
       count(DISTINCT race) AS earlier_starts_here,
       count(DISTINCT CASE WHEN r.position = 1 THEN race END) AS earlier_wins_here,
       count(DISTINCT CASE WHEN r.positionOrder <= 3 THEN race END) AS earlier_podiums_here,
       min(r.positionOrder) AS best_finish_here,
       round(toFloat(count(DISTINCT CASE WHEN r.positionOrder <= 3 THEN race END)) / count(DISTINCT race), 3) AS podium_rate_here
""",
    "graph_cypher": None,
    "scope": "The driver's Grand Prix starts at this circuit in races before the predicted race.",
}

TEMPLATES["driver_season_before"] = {
    "intent": "podium_prediction",
    "needs": ["driver_id", "race_id"],
    "optional": [],
    "hops": 2,  # Driver <- Result -> Race, Result -> Status
    "cypher": """
MATCH (target:Race {raceId: $race_id})
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(race:Race)
WHERE race.year = target.year AND race.date < target.date
MATCH (r)-[:HAS_STATUS]->(s:Status)
WHERE NOT s.status IN ['Did not qualify', 'Did not prequalify', 'Withdrew']
RETURN d.forename + ' ' + d.surname AS driver,
       target.year AS season,
       count(DISTINCT race) AS earlier_starts_this_season,
       sum(r.points) AS points_so_far,
       count(DISTINCT CASE WHEN r.position = 1 THEN race END) AS wins_so_far,
       count(DISTINCT CASE WHEN r.positionOrder <= 3 THEN race END) AS podiums_so_far
""",
    "graph_cypher": None,
    "scope": "The driver's Grand Prix results earlier in the same season, before the predicted race "
             "(Grand Prix points only, no sprints).",
}

TEMPLATES["team_season_before"] = {
    "intent": "podium_prediction",
    "needs": ["constructor_id", "race_id"],
    "optional": [],
    "hops": 2,  # Constructor <- Result -> Race, Result -> Status
    "cypher": """
MATCH (target:Race {raceId: $race_id})
MATCH (c:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(race:Race)
WHERE race.year = target.year AND race.date < target.date
MATCH (r)-[:HAS_STATUS]->(s:Status)
WITH c, target, race, r, (s.status = 'Finished' OR s.status STARTS WITH '+') AS classified
RETURN c.constructor_name AS constructor,
       target.year AS season,
       count(DISTINCT race) AS earlier_races_this_season,
       count(r) AS entries,
       sum(CASE WHEN classified THEN 1 ELSE 0 END) AS classified_entries,
       round(toFloat(sum(CASE WHEN classified THEN 1 ELSE 0 END)) / count(r), 3) AS reliability_so_far,
       sum(r.points) AS points_so_far,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums_so_far
""",
    "graph_cypher": None,
    "scope": "The team's Grand Prix entries earlier in the same season, before the predicted race. "
             "Reliability = share of entries classified.",
}

# A race named by its circuit and year ("at Monza in 2021") is looked up here, by retrieve, when the intent
# needs a race. Two rows means a double-header (e.g. 2020 at the Red Bull Ring): the user is asked which one.
RACE_AT_CIRCUIT_IN_YEAR = """
MATCH (race:Race {year: $year})-[:AT_CIRCUIT]->(:Circuit {circuitId: $circuit_id})
RETURN race.raceId AS race_id, race.year + ' ' + race.name AS race_name
ORDER BY race.date ASC
LIMIT 5
"""

# Names for display, and a driver's finish in one race (the prediction view's "actual finish" before 2003).
DRIVER_NAME_BY_ID = """
MATCH (d:Driver {driverId: $driver_id})
RETURN d.forename + ' ' + d.surname AS name
LIMIT 1
"""

RACE_NAME_BY_ID = """
MATCH (race:Race {raceId: $race_id})
RETURN race.year + ' ' + race.name AS name
LIMIT 1
"""

DRIVER_RACE_FINISH = """
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id})
RETURN r.positionOrder AS finish
ORDER BY finish ASC
LIMIT 1
"""

# The order in which retrieve tries an intent's templates: the first one whose needs are all present runs.
# A race comes before a driver or team (it is the more specific question), and a single season comes
# before a pair of seasons (a single season also fills year_from and year_to).
INTENT_TEMPLATES = {
    "driver_performance": ["driver_record"],
    "constructor_performance": ["constructor_record"],
    "head_to_head": ["teammate_head_to_head"],
    "race_result": ["race_classification"],
    "circuit_info": ["circuit_facts"],
    "qualifying_grid": ["race_grid", "driver_qualifying"],
    "pit_stops": ["race_pit_stops", "team_pit_stops"],
    "season_history": ["season_summary", "team_changes"],
    "retirements": ["driver_retirements", "constructor_retirements"],
}

# Templates used only by the podium explanation (not routed from a chat question).
FACT_TEMPLATES = ["driver_circuit_before", "driver_season_before", "team_season_before"]
