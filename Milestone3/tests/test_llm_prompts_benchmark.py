"""Prompt and benchmark structure tests; all model calls are mocked."""
import unittest
from unittest.mock import patch

from llm import answer, build_answer_prompt, build_explanation_prompt
from eval import benchmark_llm as benchmark
from eval import run_testsets as qa_evaluator


class PromptBuilderTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"driver": "Lewis Hamilton", "season": 2015, "wins": 10}]

    def test_sections_and_zero_shot(self):
        prompt = build_answer_prompt("How many wins?", "driver_stats", {}, self.rows, "2015 only")
        for section in ("PERSONA", "CONTEXT", "TASK"):
            self.assertIn(section, prompt)
        self.assertIn('"wins": 10', prompt)
        self.assertIn("2015 only", prompt)
        self.assertNotIn("VERIFIED DEMONSTRATIONS", prompt)
        self.assertNotIn("QA-002", prompt)

    def test_few_shot_has_all_verified_demos_and_differs(self):
        zero = build_answer_prompt("Question?", "intent", {}, self.rows)
        few = build_answer_prompt("Question?", "intent", {}, self.rows, prompt_style="few_shot")
        for text in ("QA-002", "QA-005", "QA-007", "571.0", "93.8%", "276", "259", "17", "14"):
            self.assertIn(text, few)
        self.assertNotEqual(zero, few)
        self.assertEqual(few.count("Current question:"), 1)
        self.assertIn("Current retrieved rows", few)

    def test_qa008_contextual_filters_ground_rows_without_repeating_fields(self):
        rows = [{"driver": "Carlos Sainz", "points": 96.0, "races": 21},
                {"driver": "Lando Norris", "points": 49.0, "races": 21}]
        scope = ("constructor_stats.season_drivers for McLaren in 2019. "
                 'Retrieval parameters: {"constructorId": 1, "year": 2019}.')
        for style in ("zero_shot", "few_shot"):
            prompt = build_answer_prompt(
                "Which drivers drove for McLaren in 2019 and how many points did each score?",
                "constructor_stats", {}, rows, scope, style)
            for phrase in ("PERSONA", "CONTEXT", "TASK", "McLaren", "2019", "96.0", "49.0",
                           "field such as season or constructor need not be repeated", "Never invent"):
                self.assertIn(phrase, prompt)
            self.assertNotIn('"season": 2019', prompt)
        few = build_answer_prompt("Q", "intent", {}, rows, scope, "few_shot")
        for demo in ("QA-002", "QA-005", "QA-007"):
            self.assertIn(demo, few)

    @patch("llm._client.complete")
    def test_empty_rows_keep_no_data_behavior_without_api(self, complete):
        result = answer("gpt_oss_20b", "Q", "driver_stats", {}, [])
        self.assertEqual(result["text"], "The knowledge graph has no data for that question")
        complete.assert_not_called()

    def test_rows_serialization_does_not_mutate_evidence(self):
        rows = [{"points": 571.0}]
        before = [dict(r) for r in rows]
        build_answer_prompt("Q", "i", {}, rows, prompt_style="few_shot")
        self.assertEqual(rows, before)

    @patch("llm._client.complete")
    def test_fewshot_call_uses_current_question_and_evidence(self, complete):
        complete.return_value = {"error": False, "text": "ok", "latency": 0, "tokens": {"input": 0, "output": 0}}
        answer("gpt_oss_20b", "How many?", "stats", {}, self.rows, prompt_style="few_shot")
        prompt = complete.call_args.args[1]
        self.assertIn("Current question: How many?", prompt)
        self.assertIn('"wins": 10', prompt)

    def test_explanation_context_is_only_prompt_block(self):
        marker = "PROMPT_BLOCK_SENTINEL"
        prompt = build_explanation_prompt(marker, "few_shot")
        self.assertEqual(prompt.count(marker), 1)
        self.assertNotIn("QA-002", prompt)
        self.assertIn("PERSONA", prompt)
        self.assertIn("CONTEXT", prompt)
        self.assertIn("TASK", prompt)


class BenchmarkTests(unittest.TestCase):
    def test_llm_evaluator_selects_requested_wins_field(self):
        rows = [{"wins": 10, "podiums": 17, "races_entered": 19}]
        headline = {"driver_stats.season_wins_podiums": "podiums"}
        question = "How many races did Lewis Hamilton win in 2015?"
        self.assertEqual(qa_evaluator.headline_values(
            "driver_stats.season_wins_podiums", rows, headline, question), [10])

    def test_llm_stage_requires_requested_wins_not_unrequested_podiums(self):
        question = "How many races did Lewis Hamilton win in 2015?"
        rows = [{"driver": "Lewis Hamilton", "wins": 10, "podiums": 17, "races_entered": 19}]
        item = {"turns": [question]}
        last = {"retrieval": {"empty": False, "template": "driver_stats.season_wins_podiums", "rows": rows}}
        gold = {"rows": rows}
        headline = {"driver_stats.season_wins_podiums": "podiums"}
        stage, detail = qa_evaluator.llm_stage(
            lambda _question, _retrieval: "Lewis Hamilton had 17 podiums.",
            item, last, gold, "no data", headline)
        self.assertEqual((stage, detail), ("rows_misread", "answer lacks [10]"))

    def test_llm_evaluator_keeps_podium_field_for_podium_question(self):
        rows = [{"wins": 10, "podiums": 17, "races_entered": 19}]
        headline = {"driver_stats.season_wins_podiums": "wins"}
        question = "How many podiums did Lewis Hamilton get in 2015?"
        self.assertEqual(qa_evaluator.headline_values(
            "driver_stats.season_wins_podiums", rows, headline, question), [17])

    def test_llm_evaluator_normalizes_unicode_whitespace_in_names(self):
        item = {"turns": ["Who scored? "]}
        last = {"retrieval": {"empty": False, "template": "team_list",
            "rows": [{"driver": "Carlos Sainz"}]}}
        gold = {"rows": [{"driver": "Carlos Sainz"}]}
        stage, detail = qa_evaluator.llm_stage(
            lambda _question, _retrieval: "Carlos\u202fSainz", item, last, gold,
            "no data", {})
        self.assertIsNone(stage)
        self.assertEqual(detail, "Carlos\u202fSainz")

    def test_llm_evaluator_accepts_circuit_alias_from_question(self):
        question = "Who finished ahead more often at Silverstone, Lewis Hamilton or Max Verstappen?"
        row = {"driver_a": "Lewis Hamilton", "driver_b": "Max Verstappen",
               "circuit": "Silverstone Circuit", "shared_races": 11,
               "a_finished_ahead": 9, "b_finished_ahead": 2}
        item = {"turns": [question]}
        last = {"retrieval": {"empty": False, "template": "head_to_head.at_circuit", "rows": [row]}}
        stage, detail = qa_evaluator.llm_stage(
            lambda _question, _retrieval: "Lewis Hamilton finished ahead more often at Silverstone.",
            item, last, {"rows": [row]}, "no data", {})
        self.assertIsNone(stage)
        self.assertIn("Silverstone", detail)
        stage, _ = qa_evaluator.llm_stage(
            lambda _question, _retrieval: "Lewis Hamilton finished ahead more often at the circuit.",
            item, last, {"rows": [row]}, "no data", {})
        self.assertEqual(stage, "rows_misread")

    def test_circuit_location_question_scores_the_location_value(self):
        rows = [{"circuit": "Autodromo Nazionale di Monza", "location": "Monza", "country": "Italy"}]
        self.assertEqual(qa_evaluator.headline_values(
            "circuit_info.location", rows, {}, "Where is Silverstone? And Monza?"), ["Monza"])

    def test_followup_retrieval_keeps_original_template_cues(self):
        from eval.run_testsets import Pipeline
        from retrieve import choose_template, normalise

        for turns, expected in (
            (["How many podiums did Charles Leclerc get in 2022?", "What about Lando Norris?"],
             "driver_stats.season_wins_podiums"),
            (["How many races did Red Bull win in 2013?", "And Mercedes?"],
             "constructor_stats.season_wins_podiums"),
            (["Who scored the most points in 2020?", "And in 2018?"],
             "season_history.points_leader"),
        ):
            pipeline = Pipeline(object())
            seen = []

            def retrieve(intent, entities, message="", session=None):
                template = choose_template(intent, normalise(entities), message)
                seen.append(template)
                return {"status": "ok", "empty": False, "message": None,
                        "template": template, "params": {}, "rows": [], "cypher": None}

            pipeline.retrieve = retrieve
            result = pipeline.run(turns)
            self.assertEqual(result[-1]["retrieval"]["template"], expected)

    def test_reported_missing_slots_route_to_the_supported_templates(self):
        import nlu
        from retrieve import choose_template, normalise
        cases = (
            ("Who won at Silverstone in 2020?", "race_result", "race_result.winner_by_circuit_year"),
            ("Which circuits are in Italy and how many races were held at each?",
             "circuit_info", "circuit_info.circuits_in_country"),
            ("What were the fastest pit stops of 2023?", "pit_stops", "pit_stops.fastest_in_season"),
        )
        for question, intent, expected in cases:
            entities = nlu.extract(question, intent).entities
            self.assertIsNone(nlu.missing_question(intent, entities), question)
            params = nlu.to_params(entities)
            self.assertEqual(choose_template(intent, normalise(params), question), expected)

    def test_followups_resolve_standalone(self):
        self.assertEqual(benchmark.standalone_question(
            {"turns": ["How many points did Max Verstappen score in 2022?", "And in 2021?"]},
            {"driverId": {"driver": "Max Verstappen"}, "year": 2021}),
            "How many points did Max Verstappen score in 2021?")
        self.assertEqual(benchmark.standalone_question(
            {"turns": ["How many podiums did Charles Leclerc get in 2022?", "What about Lando Norris?"]},
            {"driverId": {"driver": "Lando Norris"}, "year": 2022}),
            "How many podiums did Lando Norris get in 2022?")

    def test_combinations_share_identical_retrieved_context(self):
        case = {"qa_case_id": "QA-001", "original_turns": ["Q"], "resolved_standalone_question": "Q",
                "intent": "driver_stats", "retrieval_template": "driver_stats.season_points",
                "retrieval_parameters": {"year": 2023}, "retrieved_rows": [{"points": 575}], "scope": "scope"}
        records = [benchmark.build_record(case, m, s) for m in benchmark.ENABLED_MODELS for s in benchmark.STYLES]
        self.assertTrue(all(r["retrieved_rows"] == case["retrieved_rows"] for r in records))
        self.assertTrue(all(r["resolved_standalone_question"] == "Q" for r in records))
        self.assertTrue(all('"points": 575' in r["exact_prompt"] for r in records))
        self.assertEqual(len({r["retrieved_rows"][0]["points"] for r in records}), 1)

    @patch.object(benchmark, "prepare_cases")
    @patch.object(benchmark, "save")
    @patch.object(benchmark, "answer")
    def test_dry_run_makes_no_api_calls(self, call, save, prepare):
        prepare.return_value = [{"qa_case_id": "QA-001", "original_turns": ["Q"],
            "resolved_standalone_question": "Q", "intent": "driver_stats", "retrieval_template": "x",
            "retrieval_parameters": {}, "retrieved_rows": [{"wins": 1}], "scope": "scope"}]
        benchmark.main(["--dry-run", "--cases", "QA-001", "--models", "gpt_oss_20b"])
        call.assert_not_called()
        self.assertEqual(save.call_count, 1)

    def test_logging_fields_are_complete_and_no_key_field(self):
        case = {"qa_case_id": "QA-001", "original_turns": ["Q"], "resolved_standalone_question": "Q",
                "intent": "driver_stats", "retrieval_template": "x", "retrieval_parameters": {},
                "retrieved_rows": [{"wins": 3}], "scope": "scope"}
        record = benchmark.build_record(case, "gpt_oss_20b", "zero_shot")
        required = {"qa_case_id", "original_turns", "resolved_standalone_question", "intent", "retrieval_template",
                    "retrieval_parameters", "retrieved_rows", "model_key", "model_id", "prompt_style", "exact_prompt",
                    "answer", "error_status", "fallback_status", "sanitized_error_category", "latency",
                    "input_tokens", "output_tokens", "finish_reason"}
        self.assertTrue(required <= record.keys())
        self.assertFalse(any("key" in x.lower() and "model_key" != x for x in record))
        record["answer"] = "3 wins"
        self.assertEqual(benchmark.score_answer(record)["unsupported_numerical_claims"], [])

    def test_formula_one_name_does_not_create_unsupported_number(self):
        record = {"answer": "In Formula 1, Max Verstappen scored 530.0 points in 2023.",
                  "retrieved_rows": [{"driver": "Max Verstappen", "season": 2023,
                                      "points": 530.0, "races_entered": 22}],
                  "original_turns": ["How many points did Max Verstappen score in 2023?"]}
        metrics = benchmark.score_answer(record)
        self.assertEqual(metrics["unsupported_numerical_claims"], [])
        self.assertEqual(metrics["missing_expected_headline_values"], [])

    def test_unsupported_standalone_one_is_still_detected(self):
        record = {"answer": "In Formula 1, Max Verstappen scored 530.0 points in 2023 and had 1 extra win.",
                  "retrieved_rows": [{"driver": "Max Verstappen", "season": 2023,
                                      "points": 530.0, "races_entered": 22}],
                  "original_turns": ["How many points did Max Verstappen score in 2023?"]}
        metrics = benchmark.score_answer(record)
        self.assertEqual(metrics["unsupported_numerical_claims"], ["1"])

    def test_qa026_deterministic_row_and_group_counts_are_derived(self):
        rows = [{"driver": f"Driver {i}", "stops": 3 if i <= 9 else (5 if i <= 11 else 4 if i <= 14 else 2 if i == 15 else 1)}
                for i in range(1, 17)]
        for answer in (
            "16 drivers are represented; 9 drivers made 3 pit stops.",
            "There were 9 drivers with 3 pit stops.",
            "9 drivers had exactly 3 stops.",
            "3 stops (9 drivers).",
        ):
            metrics = benchmark.score_answer({"retrieval_template": "pit_stops.stops_per_driver",
                "retrieved_rows": rows, "original_turns": ["How many pit stops did each driver make?"],
                "answer": answer})
            self.assertEqual(metrics["unsupported_numerical_claims"], [], answer)
            self.assertIn("9", metrics["valid_derived_numerical_claims"], answer)
        self.assertIn("16", benchmark.score_answer({"retrieval_template": "pit_stops.stops_per_driver",
            "retrieved_rows": rows, "answer": "16 drivers are represented."})["valid_derived_numerical_claims"])
        duplicated = rows + [dict(rows[0])]
        self.assertIn("16", benchmark.score_answer({"retrieval_template": "pit_stops.stops_per_driver",
            "retrieved_rows": duplicated, "answer": "16 drivers are represented."})["valid_derived_numerical_claims"])
        self.assertIn("9", benchmark.score_answer({"retrieval_template": "pit_stops.stops_per_driver",
            "retrieved_rows": duplicated, "answer": "9 drivers made 3 pit stops."})["valid_derived_numerical_claims"])

    def test_qa026_stop_table_matches_driver_rows(self):
        values = [5, 5, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 2, 1, 3]
        rows = [{"driver": f"Driver {index}", "stops": stops}
                for index, stops in enumerate(values, start=1)]
        table = "| Driver | Stops |\n|---|---:|\n" + "\n".join(
            f"| Driver {index} | {stops} |" for index, stops in enumerate(values, start=1))
        metrics = benchmark.score_answer({"retrieval_template": "pit_stops.stops_per_driver",
            "retrieved_rows": rows, "answer": table, "original_turns": []})
        self.assertEqual(metrics["unsupported_numerical_claims"], [])

    def test_qa026_stop_table_normalizes_unicode_whitespace_in_driver_names(self):
        rows = [{"driver": "Antonio Giovinazzi", "stops": 5},
                {"driver": "Kimi Räikkönen", "stops": 4}]
        answer = "| Driver | Stops |\n|---|---:|\n| Antonio\u202fGiovinazzi | 5 |\n| Kimi\u00a0Räikkönen | 4 |"
        metrics = benchmark.score_answer({"retrieval_template": "pit_stops.stops_per_driver",
            "retrieved_rows": rows, "answer": answer,
            "original_turns": []})
        self.assertEqual(metrics["unsupported_numerical_claims"], [])

    def test_qa026_transposed_stop_table_matches_driver_groups_and_duplicate_rows(self):
        rows = [
            {"driver": "Antonio Giovinazzi", "stops": 5},
            {"driver": "Max Verstappen", "stops": 5},
            {"driver": "Kimi Räikkönen", "stops": 4},
            {"driver": "Lewis Hamilton", "stops": 4},
            {"driver": "Pierre Gasly", "stops": 4},
            {"driver": "Carlos Sainz", "stops": 3},
            {"driver": "Daniel Ricciardo", "stops": 3},
            {"driver": "Esteban Ocon", "stops": 3},
            {"driver": "Fernando Alonso", "stops": 3},
            {"driver": "George Russell", "stops": 3},
            {"driver": "Mick Schumacher", "stops": 3},
            {"driver": "Nicholas Latifi", "stops": 3},
            {"driver": "Sebastian Vettel", "stops": 3},
            {"driver": "Yuki Tsunoda", "stops": 3},
            {"driver": "Nikita Mazepin", "stops": 2},
            {"driver": "Lando Norris", "stops": 1},
        ]
        rows.append(dict(rows[5]))
        answer = ("At the 2021 Hungarian Grand Prix, pit stops per driver were: | Stops | Drivers |\n"
                  "|-------|---------|\n"
                  "| 5 | Antonio Giovinazzi, Max Verstappen |\n"
                  "| 4 | Kimi Räikkönen, Lewis Hamilton, Pierre Gasly |\n"
                  "| 3 | Carlos Sainz, Daniel Ricciardo, Esteban Ocon, Fernando Alonso, George Russell, Mick Schumacher, Nicholas Latifi, Sebastian Vettel, Yuki Tsunoda |\n"
                  "| 2 | Nikita Mazepin |\n| 1 | Lando Norris |")
        metrics = benchmark.score_answer({"retrieval_template": "pit_stops.stops_per_driver",
            "retrieved_rows": rows, "answer": answer,
            "original_turns": ["How many pit stops did each driver make at the 2021 Hungarian Grand Prix?"]})
        self.assertEqual(metrics["unsupported_numerical_claims"], [])

    def test_qa026_transposed_stop_table_rejects_wrong_driver_stop_pair(self):
        rows = [{"driver": "Carlos Sainz", "stops": 3}, {"driver": "Lando Norris", "stops": 1}]
        answer = "| Stops | Drivers |\n|-------|---------|\n| 3 | Carlos Sainz, Lando Norris |"
        metrics = benchmark.score_answer({"retrieval_template": "pit_stops.stops_per_driver",
            "retrieved_rows": rows, "answer": answer, "original_turns": []})
        self.assertEqual(metrics["unsupported_numerical_claims"], ["3"])

    def test_qa026_duplicate_rows_do_not_make_eight_driver_group_claim_true(self):
        rows = [{"driver": f"Driver {i}", "stops": 3 if i <= 9 else 1}
                for i in range(1, 17)]
        rows.extend([dict(rows[0]), dict(rows[1])])
        metrics = benchmark.score_answer({"retrieval_template": "pit_stops.stops_per_driver",
            "retrieved_rows": rows, "answer": "8 drivers made exactly 3 pit stops.", "original_turns": []})
        self.assertEqual(metrics["unsupported_numerical_claims"], ["8"])

    def test_qa026_incorrect_group_counts_are_unsupported(self):
        rows = [{"driver": f"Driver {i}", "stops": 3 if i <= 9 else 2} for i in range(1, 17)]
        for answer in ("8 drivers made 3 pit stops.", "3 stops (8 drivers).",
                       "There were 8 drivers with 3 pit stops."):
            metrics = benchmark.score_answer({"retrieval_template": "pit_stops.stops_per_driver",
                "retrieved_rows": rows, "answer": answer, "original_turns": []})
            self.assertIn("8", metrics["unsupported_numerical_claims"], answer)

    def test_qa026_fewest_stop_claim_requires_supported_minimum(self):
        rows = [{"driver": f"Driver {chr(64 + i)}", "stops": 3 if i <= 9 else 2 if i == 10 else 1}
                for i in range(1, 17)]
        accepted = benchmark.score_answer({"retrieval_template": "pit_stops.stops_per_driver",
            "retrieved_rows": rows, "answer": "The fewest was 1 (Driver K).", "original_turns": []})
        rejected = benchmark.score_answer({"retrieval_template": "pit_stops.stops_per_driver",
            "retrieved_rows": rows, "answer": "The fewest was 2 (Driver J).", "original_turns": []})
        self.assertEqual(accepted["unsupported_numerical_claims"], [])
        self.assertEqual(rejected["unsupported_numerical_claims"], ["2"])

    def test_qa008_table_cells_match_headers_and_driver_rows(self):
        record = {"retrieval_template": "constructor_stats.season_drivers",
            "retrieved_rows": [{"driver": "Carlos Sainz", "points": 96.0, "races": 21},
                               {"driver": "Lando Norris", "points": 49.0, "races": 21}],
            "answer": "| Driver | Points | Races |\n|---|---:|---:|\n| Carlos Sainz | 96.0 | 21 |\n| Lando Norris | 49.0 | 21 |",
            "original_turns": ["Which drivers scored points?"]}
        metrics = benchmark.score_answer(record)
        self.assertEqual(metrics["unsupported_numerical_claims"], [])
        self.assertEqual(metrics["missing_expected_headline_values"], [])

    def test_table_with_wrong_entity_value_association_is_unsupported(self):
        record = {"retrieval_template": "constructor_stats.season_drivers",
            "retrieved_rows": [{"driver": "Carlos Sainz", "points": 96.0},
                               {"driver": "Lando Norris", "points": 49.0}],
            "answer": "| Driver | Points |\n|---|---:|\n| Carlos Sainz | 49.0 |\n| Lando Norris | 96.0 |",
            "original_turns": []}
        metrics = benchmark.score_answer(record)
        self.assertEqual(metrics["unsupported_numerical_claims"], ["49", "96"])

    def test_qa013_table_positions_match_driver_identity(self):
        rows = [{"driver": "Max Verstappen", "position": 1},
                {"driver": "Sebastian Vettel", "position": 2},
                {"driver": "Daniil Kvyat", "position": 3}]
        record = {"retrieval_template": "race_result.podium", "retrieved_rows": rows,
            "answer": "| Position | Driver |\n|---:|---|\n| 1 | Max Verstappen |\n| 2 | Sebastian Vettel |\n| 3 | Daniil Kvyat |", "original_turns": []}
        self.assertEqual(benchmark.score_answer(record)["unsupported_numerical_claims"], [])

    def test_qa013_numbered_podium_entries_match_driver_position_pairs(self):
        rows = [{"driver": "Max Verstappen", "position": 1},
                {"driver": "Sebastian Vettel", "position": 2},
                {"driver": "Daniil Kvyat", "position": 3}]
        record = {"retrieval_template": "race_result.podium", "retrieved_rows": rows,
            "answer": ("1. Max Verstappen – Red Bull\n"
                      "2. Sebastian Vettel – Ferrari\n"
                      "3. Daniil Kvyat – Toro Rosso"), "original_turns": []}
        self.assertEqual(benchmark.score_answer(record)["unsupported_numerical_claims"], [])

    def test_qa013_wrong_numbered_driver_position_pair_is_unsupported(self):
        rows = [{"driver": "Max Verstappen", "position": 1},
                {"driver": "Sebastian Vettel", "position": 2},
                {"driver": "Daniil Kvyat", "position": 3}]
        record = {"retrieval_template": "race_result.podium", "retrieved_rows": rows,
            "answer": ("1. Max Verstappen\n"
                      "2. Daniil Kvyat\n"
                      "3. Sebastian Vettel"), "original_turns": []}
        self.assertEqual(benchmark.score_answer(record)["unsupported_numerical_claims"], ["2", "3"])

    def test_qa013_p_prefix_positions_match_driver_position_pairs(self):
        rows = [{"driver": "Max Verstappen", "position": 1},
                {"driver": "Sebastian Vettel", "position": 2},
                {"driver": "Daniil Kvyat", "position": 3}]
        record = {"retrieval_template": "race_result.podium", "retrieved_rows": rows,
            "answer": "P1 Max Verstappen; P2 Sebastian Vettel; P3 Daniil Kvyat.", "original_turns": []}
        self.assertEqual(benchmark.score_answer(record)["unsupported_numerical_claims"], [])

    def test_qa024_grid_finish_and_places_gained_are_supported(self):
        row = {"driver": "Valtteri Bottas", "grid": 19, "finish": 3, "places_gained": 16}
        record = {"retrieval_template": "qualifying.grid_gains", "retrieved_rows": [row],
            "answer": "Valtteri Bottas moved from grid position 19 to finish position 3, gaining 16 places.",
            "original_turns": []}
        self.assertEqual(benchmark.score_answer(record)["unsupported_numerical_claims"], [])

    def test_qa054_coordinates_and_altitude_aliases_are_supported(self):
        record = {"retrieval_template": "circuit_info.location",
            "retrieved_rows": [{"circuit": "Monza", "latitude": 45.6156,
                                "longitude": 9.28111, "altitude_m": 162}],
            "answer": "Monza coordinates: latitude 45.6156, longitude 9.28111; altitude 162 m.",
            "original_turns": []}
        self.assertEqual(benchmark.score_answer(record)["unsupported_numerical_claims"], [])

    def test_coordinates_header_matches_both_coordinate_fields(self):
        record = {"retrieval_template": "circuit_info.location",
            "retrieved_rows": [{"circuit": "Monza", "latitude": 45.6156,
                                "longitude": 9.28111, "altitude_m": 162}],
            "answer": "| Circuit | Coordinates | Altitude |\n|---|---|---:|\n| Monza | 45.6156, 9.28111 | 162 |",
            "original_turns": []}
        self.assertEqual(benchmark.score_answer(record)["unsupported_numerical_claims"], [])

    def test_iso_date_is_one_grounded_occurrence(self):
        record = {"retrieval_template": "race_result.podium",
            "retrieved_rows": [{"date": "2019-07-28"}], "answer": "The race date was 2019-07-28.",
            "original_turns": []}
        metrics = benchmark.score_answer(record)
        self.assertEqual(metrics["unsupported_numerical_claims"], [])
        self.assertEqual(metrics["unsupported_numerical_occurrences"], [])

    def test_natural_language_dates_are_grounded_as_complete_date_expressions(self):
        for date_text in ("28 July 2019", "July 28, 2019"):
            with self.subTest(date_text=date_text):
                record = {"retrieval_template": "race_result.podium",
                    "retrieved_rows": [{"date": "2019-07-28"}],
                    "answer": f"The race date was {date_text}.", "original_turns": []}
                metrics = benchmark.score_answer(record)
                self.assertEqual(metrics["unsupported_numerical_claims"], [])
                self.assertEqual(metrics["unsupported_numerical_occurrences"], [])

    def test_natural_date_does_not_hide_an_unrelated_unsupported_number(self):
        record = {"retrieval_template": "race_result.podium",
            "retrieved_rows": [{"date": "2019-07-28"}],
            "answer": "The race date was July 28, 2019; the event had 99 safety cars.",
            "original_turns": []}
        metrics = benchmark.score_answer(record)
        self.assertEqual(metrics["unsupported_numerical_claims"], ["99"])
        self.assertEqual([item["text"] for item in metrics["unsupported_numerical_occurrences"]], ["99"])

    def test_unsupported_natural_date_is_one_unsupported_expression(self):
        record = {"retrieval_template": "race_result.podium",
            "retrieved_rows": [{"date": "2019-07-28"}], "answer": "The race date was 29 July 2019.",
            "original_turns": []}
        metrics = benchmark.score_answer(record)
        self.assertEqual(metrics["unsupported_numerical_claims"], ["29 July 2019"])

    def test_ordinal_positions_are_supported_only_by_position_rows(self):
        rows = [{"driver": "Max Verstappen", "position": 1},
                {"driver": "Sebastian Vettel", "position": 2},
                {"driver": "Daniil Kvyat", "position": 3}]
        record = {"retrieval_template": "race_result.podium", "retrieved_rows": rows,
            "answer": "Max Verstappen finished 1st, Sebastian Vettel 2nd, and Daniil Kvyat 3rd.",
            "original_turns": []}
        self.assertEqual(benchmark.score_answer(record)["unsupported_numerical_claims"], [])
        record["answer"] = "An unrelated driver finished 1st."
        self.assertEqual(benchmark.score_answer(record)["unsupported_numerical_claims"], ["1"])

    def test_qa031_returned_team_change_rows_support_count(self):
        rows = [{"driver": f"Driver {i}", "teams_in_year_a": ["A"], "teams_in_year_b": ["B"]}
                for i in range(6)]
        metrics = benchmark.score_answer({"retrieval_template": "season_history.team_changes",
            "retrieved_rows": rows, "answer": "6 drivers changed teams.", "original_turns": []})
        self.assertEqual(metrics["unsupported_numerical_claims"], [])
        self.assertEqual(metrics["valid_derived_numerical_claims"], ["6"])

    def test_team_change_count_uses_distinct_valid_changes(self):
        valid = [{"driver": f"Driver {i}", "teams_in_year_a": ["A"], "teams_in_year_b": ["B"]}
                 for i in range(6)]
        duplicate = valid + [dict(valid[0])]
        metrics = benchmark.score_answer({"retrieval_template": "season_history.team_changes",
            "retrieved_rows": duplicate, "answer": "6 drivers changed teams.", "original_turns": []})
        self.assertEqual(metrics["unsupported_numerical_claims"], [])
        self.assertEqual(metrics["valid_derived_numerical_claims"], ["6"])

    def test_team_change_rows_with_missing_or_unchanged_teams_do_not_count(self):
        valid = [{"driver": f"Driver {i}", "teams_in_year_a": ["A"], "teams_in_year_b": ["B"]}
                 for i in range(5)]
        rows = valid + [
            {"driver": "Missing team", "teams_in_year_a": ["A"], "teams_in_year_b": None},
            {"driver": "Same team", "teams_in_year_a": ["A"], "teams_in_year_b": ["A"]},
        ]
        metrics = benchmark.score_answer({"retrieval_template": "season_history.team_changes",
            "retrieved_rows": rows, "answer": "7 drivers changed teams.", "original_turns": []})
        self.assertEqual(metrics["valid_derived_numerical_claims"], [])
        self.assertEqual(metrics["unsupported_numerical_claims"], ["7"])

    def test_team_change_incorrect_count_is_unsupported(self):
        rows = [{"driver": f"Driver {i}", "teams_in_year_a": ["A"], "teams_in_year_b": ["B"]}
                for i in range(6)]
        metrics = benchmark.score_answer({"retrieval_template": "season_history.team_changes",
            "retrieved_rows": rows, "answer": "5 drivers changed teams.", "original_turns": []})
        self.assertEqual(metrics["unsupported_numerical_claims"], ["5"])

    def test_same_number_in_unrelated_claim_remains_unsupported(self):
        rows = [{"driver": f"Driver {i}", "teams_in_year_a": ["A"], "teams_in_year_b": ["B"]}
                for i in range(6)]
        metrics = benchmark.score_answer({"retrieval_template": "season_history.team_changes",
            "retrieved_rows": rows,
            "answer": "6 drivers changed teams. The race had 6 safety cars.", "original_turns": []})
        self.assertEqual(metrics["valid_derived_numerical_claims"], ["6"])
        self.assertEqual(metrics["unsupported_numerical_claims"], ["6"])
        self.assertEqual(len(metrics["unsupported_numerical_occurrences"]), 1)

    def test_qa052_requires_podiums_but_not_other_stats(self):
        record = {"retrieval_template": "driver_stats.season_wins_podiums",
                  "resolved_standalone_question": "How many podiums did Lando Norris get in 2022?",
                  "original_turns": ["How many podiums did Lando Norris get in 2022?"],
                  "retrieved_rows": [{"driver": "Lando Norris", "season": 2022, "wins": 0,
                                      "podiums": 1, "races_entered": 22}], "answer": "1 podium"}
        metrics = benchmark.score_answer(record)
        self.assertEqual(metrics["missing_expected_headline_values"], [])
        record["answer"] = "No podium count was provided."
        self.assertEqual(benchmark.score_answer(record)["missing_expected_headline_values"], [1])

    def test_irrelevant_number_is_not_accepted_as_row_count(self):
        metrics = benchmark.score_answer({"retrieval_template": "season_history.team_changes",
            "retrieved_rows": [{"driver": "A"}, {"driver": "B"}], "original_turns": [],
            "answer": "9 drivers changed teams."})
        self.assertEqual(metrics["unsupported_numerical_claims"], ["9"])


if __name__ == "__main__":
    unittest.main()
