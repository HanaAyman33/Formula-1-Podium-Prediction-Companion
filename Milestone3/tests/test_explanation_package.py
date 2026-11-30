"""Structural tests for prediction/explanation_package.merge_package (no Neo4j needed: facts are a stub with the real shape).
Run: python tests/test_explanation_package.py
"""
import copy
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "prediction"))
import explanation_package as E   # noqa: E402
import predict as P               # noqa: E402
import prerace_facts as PF        # noqa: E402

RACE, DRIVER, CUTOFF = 1073, 830, "2021-12-12"


def _stub_facts():
    F = dict(
        entry=dict(race="Abu Dhabi Grand Prix", season=2021, round=22, race_date=CUTOFF, circuit_id=24, circuit="Yas Marina Circuit",
                   driver="Max Verstappen", constructor_id=9, constructor="Red Bull", grid=1, quali_position=1, q1=None, q2=None, q3=None),
        driver_circuit=dict(prior_starts=6, wins=0, podiums=2, best_finish=2, avg_classified_finish=5.0, latest_race_used="2019-12-01"),
        driver_form=dict(races_considered=10, podiums=7, not_classified=1, avg_finish_order=2.9, last_races=["2021 Saudi Arabian Grand Prix: P2"], latest_race_used="2021-12-05"),
        driver_season=dict(races_so_far=21, points=369.5, wins=9, podiums=17, points_rank=1, drivers_scored=21, season=2021, latest_race_used="2021-12-05"),
        constructor_reliability=dict(constructor="Red Bull", races_considered=10, entries=20, classified_finishes=18, retirements=2, mechanical_retirements=1, finish_rate_pct=90.0, latest_race_used="2021-12-05"),
        constructor_form=dict(constructor="Red Bull", races_considered=10, points=400, podium_finishes=14, avg_finish_order=3.5, latest_race_used="2021-12-05"),
        circuit_front_row=dict(circuit="Yas Marina Circuit", races_considered=8, front_row_starts=16, front_row_podiums=9, podium_rate_pct=56.3, latest_race_used="2019-12-01"),
    )
    s = PF.sentences_from(F, CUTOFF)
    return dict(race_id=RACE, driver_id=DRIVER, constructor_id=9, cutoff_date=CUTOFF, facts=F, sentences=s,
                prompt_block=PF.to_prompt_block(s, CUTOFF), queries=[])


def test_actual_finish_stays_out_of_the_prompt():
    pred = P.predict_known(RACE, DRIVER)
    pred["actual_finish"] = 77                       # sentinel: any leak into the prompt would show "77"
    pkg = E.merge_package(pred, _stub_facts(), RACE, DRIVER, 9)
    assert "77" not in pkg["prompt_block"] and pkg["display"]["actual_finish"] == 77


def test_every_contribution_has_a_fact_or_the_no_fact_line():
    pkg = E.merge_package(P.predict_known(RACE, DRIVER), _stub_facts(), RACE, DRIVER, 9)
    for c in pkg["contributions"]["up"] + pkg["contributions"]["down"]:
        assert c["fact"], c
        assert (c["fact_key"] is None) == (c["fact"] == E.NO_FACT) or c["fact_key"] is not None
    assert all(pkg["checks"][k] in (True, None) for k in pkg["checks"])


def test_missing_graph_entry_still_gives_a_prompt():
    pkg = E.merge_package(P.predict_known(RACE, DRIVER), None, RACE, DRIVER, 9)
    assert "none, the graph has no entry" in pkg["prompt_block"] and pkg["facts"] is None


def test_window_mismatch_is_reported():
    f = _stub_facts(); f["facts"]["driver_form"]["races_considered"] = 5
    pkg = E.merge_package(P.predict_known(RACE, DRIVER), f, RACE, DRIVER, 9)
    assert pkg["checks"]["driver_form_window_matches_model"] is False


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t(); print("ok", t.__name__)
    print(f"{len(tests)} passed")
