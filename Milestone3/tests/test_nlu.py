"""Checks for Member 1's part, one per behaviour the milestone asks for.

    python tests/test_nlu.py          (or: pytest tests/)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nlu.entities import extract, missing_question, missing_slots, to_params   # noqa: E402
from nlu.rules import classify_rules                                            # noqa: E402


def names(ex):
    return [d["name"] for d in ex.entities["drivers"]]


def test_full_name_and_surname():
    assert names(extract("How many podiums did Charles Leclerc get in 2022?")) == ["Charles Leclerc"]
    assert names(extract("How many podiums did Leclerc get in 2022?")) == ["Charles Leclerc"]


def test_ambiguous_surname_asks():
    ex = extract("How many points did Schumacher score?", "driver_stats")
    assert ex.ambiguous and ex.ambiguous[0]["slot"] == "driver"
    assert "Michael Schumacher" in ex.question() and "Mick Schumacher" in ex.question()


def test_season_narrows_an_ambiguous_surname():
    assert names(extract("Schumacher points in 2021", "driver_stats")) == ["Mick Schumacher"]


def test_constructor_aliases():
    for text, team in [("redbull points in 2022", "Red Bull"), ("mercedes amg wins in 2019", "Mercedes"),
                       ("How reliable was Williams between 2014 and 2021?", "Williams")]:
        ex = extract(text, "constructor_stats")
        assert [c["name"] for c in ex.entities["constructors"]] == [team], text


def test_team_name_that_is_also_a_surname():
    ex = extract("Who finished ahead more often, Norris or Ricciardo at McLaren?", "head_to_head")
    assert names(ex) == ["Lando Norris", "Daniel Ricciardo"]
    assert [c["name"] for c in ex.entities["constructors"]] == ["McLaren"]


def test_circuit_by_name_or_city():
    assert extract("Where is Suzuka?").entities["circuit"]["circuit_id"] == 22
    assert extract("races held in Montreal").entities["circuit"]["circuit_id"] == 7
    assert extract("Hamilton at Monaco").entities["circuit"]["circuit_id"] == 6


def test_race_by_name_and_year():
    p = to_params(extract("Who won the 2019 German Grand Prix?", "race_result").entities)
    assert p["race_id"] == 1020 and p["season"] == 2019


def test_race_without_year_asks():
    ex = extract("Who won the British GP?", "race_result")
    assert missing_question("race_result", ex.entities) == "Which year of that Grand Prix?"


def test_race_from_circuit_and_year():
    assert to_params(extract("Who won at Monaco in 2018?", "race_result").entities)["race_id"] == 994


def test_year_ranges():
    e = extract("How reliable was Williams between 2014 and 2021?").entities
    assert (e["year_from"], e["year_to"]) == (2014, 2021)
    e = extract("wins at Silverstone before 2020").entities
    assert e["year_to"] == 2019                       # races dated before 2020-01-01
    e = extract("Perez points 2014-21").entities
    assert (e["year_from"], e["year_to"]) == (2014, 2021)


def test_missing_required_entity_asks():
    e = extract("How many points did he score in 2019?", "driver_stats")
    assert "driver" in e.references
    assert missing_slots("driver_stats", e.entities) == ["driver"]
    e = extract("Compare Norris with his teammate", "head_to_head").entities
    assert missing_question("head_to_head", e) == "Which driver should I compare them with?"


def test_typo_and_no_false_match():
    assert names(extract("How many points did Verstapen score in 2021?")) == ["Max Verstappen"]
    assert names(extract("Recommend a good book about space")) == []          # not the driver "Pace"
    assert names(extract("Which driver gained the most places at Monza in 2021?")) == []  # not "Paddy Driver"


def test_follow_ups_keep_the_cached_intent():
    for text in ["And in 2020?", "What about Norris?", "2021?"]:
        assert classify_rules(text).label == "follow_up", text


def test_reported_standard_intents_and_country_context():
    assert classify_rules("Who retired from the 2021 British Grand Prix and why?").label == "race_result"
    assert classify_rules("Which driver has won the most races at Spa?").label == "circuit_info"
    assert classify_rules("Who scored the most points in 2021?").label == "season_history"
    assert classify_rules("Which Grands Prix were held in 2022?").label == "season_history"
    ex = extract("Which circuits are in Italy and how many races were held at each?", "circuit_info")
    assert ex.entities["country"] == "Italy"
    assert to_params(ex.entities)["country"] == "Italy"
    assert missing_question("circuit_info", ex.entities) is None


def test_circuit_year_and_season_only_queries_have_sufficient_slots():
    circuit_query = "Who won at Silverstone in 2020?"
    circuit_entities = extract(circuit_query, "race_result").entities
    assert missing_question("race_result", circuit_entities) is None
    params = to_params(circuit_entities)
    assert params["circuit_id"] == 9 and params["season"] == 2020

    pit_query = "What were the fastest pit stops of 2023?"
    pit_entities = extract(pit_query, "pit_stops").entities
    assert missing_question("pit_stops", pit_entities) is None
    assert to_params(pit_entities)["season"] == 2023


def test_out_of_scope():
    for text in ["Who won the 2022 Champions League?", "What is Max Verstappen's salary?",
                 "Who won the sprint at Interlagos in 2021?", "What is the capital of France?"]:
        assert classify_rules(text).label == "out_of_scope", text
    # a pronoun question with an F1 pattern is not out of scope
    assert classify_rules("How many points did he score in 2019?").label == "driver_stats"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {t.__name__} {e}")
    print(f"\n{len(tests) - failed} of {len(tests)} passed")
    sys.exit(1 if failed else 0)
