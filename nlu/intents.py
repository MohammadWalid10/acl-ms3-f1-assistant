"""intents.py - the intent labels the assistant recognises (brief 1.a and 2.a).

Each intent has:
- description: one line saying which questions belong to it (the LLM classifier's prompt uses it);
- examples:    4-5 different questions, not rewordings of one (both classifiers are built from them, and
               the labelled test set in eval/intent_test_set.csv must not repeat them);
- needs:       the entities its Cypher templates need, as a list of alternatives. Any one alternative
               fully present is enough. [["race"], ["driver"]] means "a race, or a driver".

The nine retrieval labels are Member 2's question types (retrieval/templates.py, INTENT_TEMPLATES), so the
label the classifier returns is the key retrieve() picks the template by. out_of_scope and
podium_prediction have no template: the app routes them before retrieval.

Slots in `needs`: "driver", "second driver", "team", "circuit", "race", "season" (a season or a range).
"""

INTENTS = {
    "driver_performance": {
        "description": "A driver's starts, wins, podiums, points or average finish, over a season, a range "
                       "of years, a whole career or at one circuit.",
        "examples": [
            "How many wins did Hamilton have at Silverstone before 2020?",
            "How many points did Lando Norris score in 2024?",
            "What is Max Verstappen's average finishing position at Monza?",
            "How many races has Fernando Alonso started in his career?",
        ],
        "needs": [["driver"]],
    },
    "constructor_performance": {
        "description": "A team's points, wins, podiums or reliability over a season or a period.",
        "examples": [
            "How reliable was Williams between 2014 and 2021?",
            "How many points did Ferrari score in 2019?",
            "How many wins did Red Bull get in 2023?",
            "How many podiums has McLaren had since 2020?",
        ],
        "needs": [["team"]],
    },
    "head_to_head": {
        "description": "Two drivers compared in the races they shared as teammates: who finished ahead, "
                       "scored more points or out-qualified the other.",
        "examples": [
            "Who finished ahead more often, Norris or Ricciardo at McLaren?",
            "Compare Hamilton and Bottas as teammates at Mercedes.",
            "How did Leclerc do against Sainz at Ferrari in 2022?",
            "Which teammate scored more points in 2021, Russell or Latifi?",
        ],
        "needs": [["driver", "second driver"]],
    },
    "race_result": {
        "description": "The result of one Grand Prix (named by Grand Prix and year): the winner, the "
                       "podium, the top 10 or the fastest lap.",
        "examples": [
            "Who won the 2019 German Grand Prix?",
            "What was the podium at the 2021 Abu Dhabi Grand Prix?",
            "Who finished in the top 10 at the 2023 Monaco GP?",
            "Who set the fastest lap at the 2020 Italian Grand Prix?",
        ],
        "needs": [["race"]],
    },
    "circuit_info": {
        "description": "Facts about a circuit: where it is, how many Grands Prix it hosted, its first and "
                       "last year, and who won most there.",
        "examples": [
            "Where is the Suzuka circuit located?",
            "How many Grands Prix have been held at Monza?",
            "When was the first race at Silverstone?",
            "Who has won the most races at Circuit de Monaco?",
        ],
        "needs": [["circuit"]],
    },
    "qualifying_grid": {
        "description": "Qualifying and the starting grid: a race's pole sitter, front row or places gained "
                       "from the grid; or a driver's poles, front-row starts and Q3 appearances.",
        "examples": [
            "Who took pole position at the 2021 British Grand Prix?",
            "Which driver gained the most places from the grid at Monza in 2021?",
            "How many Q3 appearances did Norris have in 2020?",
            "How many front-row starts did Hamilton get in 2019?",
        ],
        "needs": [["race"], ["driver"]],
    },
    "pit_stops": {
        "description": "Pit stops: a race's fastest stop and stops per driver, or a team's number of stops "
                       "and average stop time.",
        "examples": [
            "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
            "How many pit stops did each driver make at the 2022 Dutch Grand Prix?",
            "What was Red Bull's average pit stop time in 2023?",
            "How many stops did Mercedes make in 2021?",
        ],
        "needs": [["race"], ["team"]],
    },
    "season_history": {
        "description": "A whole season: its races, its drivers, how many different winners, the points "
                       "leader; or the drivers who changed teams between two seasons.",
        "examples": [
            "Which drivers changed teams between 2020 and 2021?",
            "Who led the championship on points in 2016?",
            "How many races were held in the 2020 season?",
            "How many different drivers won a race in 2012?",
        ],
        "needs": [["season"]],
    },
    "retirements": {
        "description": "Why and how often a driver or a team did not finish races (retirements, DNFs, "
                       "mechanical failures, accidents).",
        "examples": [
            "How many times did Leclerc fail to finish in 2022?",
            "Why did Alonso retire from races in 2015?",
            "How many DNFs did Haas have in 2019?",
            "What were Ferrari's most common reasons for retiring in 2022?",
        ],
        "needs": [["driver"], ["team"]],
    },
    "out_of_scope": {
        "description": "Not about Formula 1, or about F1 data the knowledge graph does not hold: weather, "
                       "tyres, lap-by-lap times, sprint races, championship standings tables, salaries, "
                       "or anything after the 2024 season.",
        "examples": [
            "What is the best pizza place in Cairo?",
            "Will it rain during the Silverstone race?",
            "Which tyre compound did Hamilton start on at Monza in 2021?",
            "What was Norris's time on lap 30 of the 2024 Italian Grand Prix?",
            "How much does Lewis Hamilton earn per year?",
        ],
        "needs": [],
    },
    "podium_prediction": {
        "description": "Asks the podium model to predict or estimate whether a driver finishes in the top "
                       "three at a given race.",
        "examples": [
            "Predict Norris at the 2024 Miami Grand Prix.",
            "Will Leclerc finish on the podium at the 2024 Monaco Grand Prix starting from pole?",
            "What are Piastri's chances of a podium at the 2023 Japanese Grand Prix?",
            "Could Russell make the top three at the 2024 British Grand Prix from P5?",
        ],
        "needs": [["driver", "race"]],
    },
}

# The 11 labels, in the order above (a dict keeps the order its keys were written in).
LABELS = list(INTENTS)
