# Task F: Error analysis

## Setup

The QA set has 69 items: 32 standard, 8 empty-result, 9 ambiguous, 6 follow-up, 10 out-of-scope and 4 missing-entity. There are also 8 prediction cases. No answers are typed by hand. For each item, `run_testsets.py` runs the gold template against Neo4j at evaluation time and compares the rows the pipeline returned with it. The pipeline under test is classify, extract, merge with the session cache, clarify, then retrieve, and each failure is assigned to the first stage that fails.

## Results

The baseline run passed 58/69 (84%). After fixing the retrieval keyword matching and passing the last full question on follow-up turns, it passed 61/69 (88%). The run after aligning the driver form window with the model (see Improvement) gave the same 61/69, so that change did not affect retrieval. All ambiguous, empty-result, out-of-scope and missing-entity items pass. The 8 remaining failures are 5 intent and 3 entity failures in the classifier and extractor code owned by Member 1, and three of them (QA-014, QA-020 and QA-028) are probes that were written on purpose to expose known gaps. The prediction cases pass 8/8, and the saved model still reproduces its Milestone 1 predictions.

| Stage | Baseline to after | Example | Root cause | Fix |
| --- | --- | --- | --- | --- |
| Intent | 5 to 5 | QA-016 "Who retired from the 2021 British Grand Prix and why?" was labelled `constructor_stats`, not `race_result`. | In the rules classifier, `retire` (3 points) outweighs the race entity (1 point). | Weight `retire` lower when a race is named, or add a `who retired` pattern to `race_result`. |
| Entity | 3 to 3 | QA-014 "Who won at Silverstone in 2020?" got "Which race do you mean?". | Silverstone held two races in 2020, so no `race_id` resolves, and `REQUIRED['race_result']` needs one. | Accept circuit and year for `race_result`. |
| Query | 3 to 0 | QA-011 "Who outqualified the other more often, Lando Norris or Daniel Ricciardo?" ran `finish_ahead` instead of `qualifying_battle`. | `\bqualif` does not match "outqualified". | Match `outqualif` (applied). QA-052 and QA-053 were fixed by passing the last full question on follow-ups. |
| Rows misread | not tested with the real model | Injected fault: the answer to QA-001 omitted the headline value 530. | Detected by the harness: "answer lacks [530.0]". | Run with the real answer function once Member 3's code is connected. |
| Hallucination | not tested with the real model | Injected fault: the answer to QA-001 added "987 thousand fans", and the answer to QA-033 (no data) gave a number instead of the no-data message. | Both detected by the harness. | Run with the real answer function once Member 3's code is connected. |

The other intent failures are QA-019, QA-029, QA-032 and QA-051, and their causes have not been analysed yet. The other entity failures are QA-020, where the extractor has no country slot, and QA-028, where a season-only pit stop question is answered with a clarifying question because `REQUIRED['pit_stops']` only accepts a race or a driver and season.

## Improvement

The pre-race fact for driver form looked at the driver's last 5 races, while the model's driver form features (`drv_podium_rate_w10` and `drv_finish_rel_w10`) use the last 10. A SHAP contribution and its graph fact were therefore describing two different periods and could appear to contradict each other in the explanation. The default window in `prerace_facts.py` is now 10, and the explanation package reports in its checks whether the window used matches the model. A second problem was found while checking PR-07 on the live graph. For a what-if or form input, the entry fact still showed the stored grid position (P1) while the model had scored P20, so the prompt contradicted itself. The package now rewrites the entry fact with the values that were scored, and PR-07 shows P20. Neither change altered any prediction, since both affect only the explanation text.

## Prediction cases and the explanation package

All 8 prediction cases pass, with at least one predicted podium and one predicted non-podium. PR-07 (Verstappen starting 20th with no qualifying time) scores 0.506, below the PR-01 score of 0.953 as required and just below the decision threshold of 0.671. PR-06 (Alonso starting 5th) scores 0.683, which is a borderline podium. The merged package for the explanation was run live against the graph for 7 cases, and every consistency check passed: SHAP present, graph facts before the race date, graph grid equal to the model grid, and a driver form window equal to the model's. These checks cover structure, leakage and consistency. They do not show that an LLM's wording stays faithful to the package, which can only be tested with Member 3's answer function.

For context, a global SHAP run on 400 held-out races from 2022 to 2024 puts about 51% of the model's total effect on starting position, 19% on driver form and record, 17% on team form and standing, 7% on the qualifying gap and 6% on race context. This describes what the model relies on and not what wins races, and a few small effects (for example `q1_gap_pct`) have signs that come from overlap with correlated features and should not be interpreted.

## Remaining limitations

The model score is not a calibrated probability, because the model was trained with up-weighted podiums, so it ranks entries well but 0.80 does not mean an 80% chance. When an input is missing, its SHAP effect comes from the model's imputation and not from real information about the driver, and the explanation prompt says so. The graph gives Verstappen 530 points in 2023 against 575 officially because `Create_kg.py` does not load sprint results. The 2021 Italian Grand Prix entry shows grid P1 with qualifying P3, a gap we have not investigated and which may be linked to the sprint format that the graph does not hold. The rows-misread and hallucination stages have so far only been exercised with injected faults, so they show that the harness catches these errors and not that the language model avoids them.

## Evidence

Files in `eval/results/`: `qa_results_baseline.json`, `qa_results_after.json`, `error_analysis_baseline.md`, `error_analysis_after.md`, `qa_results_misread.json`, `qa_results_halluc.json` and `prediction_results.json`. The explanation package is in `prediction/explanation_package.py`, its tests are in `tests/test_explanation_package.py`, and the global importance output is in `prediction/global_importance.json`.
