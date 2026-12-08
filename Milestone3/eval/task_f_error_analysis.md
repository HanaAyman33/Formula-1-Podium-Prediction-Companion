# Task F: Error analysis

## Setup

The QA set has 69 items: 32 standard (one for each of the 32 templates), 8 empty-result, 9 ambiguous, 6 follow-up,
10 out-of-scope and 4 missing-entity. There are also 8 prediction cases. No answer is typed by hand. For each item,
`eval/run_testsets.py` runs the gold template against Neo4j at evaluation time and compares the rows the pipeline
returned with those rows. The pipeline under test is the app's own `ChatSession`: classify, extract, merge with the
session cache, clarify, then retrieve. With `--llm` the generated answer is scored as well. Each failure is assigned
to the first stage that fails: intent, entity, query, rows misread, hallucination.

## Results over time

| Run | Date | Passed | Intent | Entity | Query | Rows misread | Hallucination |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (`error_analysis_baseline.md`) | 28 Nov | 58/69 | 5 | 3 | 3 | – | – |
| After retrieval fixes (`error_analysis_after.md`) | 28 Nov | 61/69 | 5 | 3 | 0 | – | – |
| Final, retrieval only (`error_analysis_final.md`) | 8 Dec | **69/69** | 0 | 0 | 0 | – | – |
| Final, with the real LLM (`error_analysis_llm.md`) | 8 Dec | **69/69** | 0 | 0 | 0 | 0 | 0 |

The last run passes every answerable item's retrieved rows to `openai/gpt-oss-20b` through
`llm/eval_adapter.py` and checks the answer: every headline value must appear, and every number must come from the
rows or the question. Before 8 December these two stages had only been exercised with injected faults
(`error_analysis_misread.md`, `error_analysis_halluc.md`: an answer that drops 530 and one that adds "987 thousand
fans" were both caught), which showed that the harness works but not that the model behaves.

## Failures by stage, with examples

| Stage | Example | Root cause | Status |
| --- | --- | --- | --- |
| Intent | QA-016 "Who retired from the 2021 British Grand Prix and why?" was labelled `constructor_stats`. | In the rules classifier, `retire` (3 points) outweighed the race entity (1 point). | Passes since the 5 Dec run, like QA-019, QA-029, QA-032 and QA-051. |
| Entity | QA-014 "Who won at Silverstone in 2020?" got "Which race do you mean?". | Silverstone held two races in 2020, so no single race resolves, and `race_result` required one. | Passes: circuit + year runs `race_result.winner_by_circuit_year`, which returns both races. QA-020 (no country slot) and QA-028 (season-only pit stops) pass as well. |
| Query | QA-011 "Who outqualified the other more often, Norris or Ricciardo?" ran `finish_ahead`. | `\bqualif` does not match "outqualified". | Fixed (`outqualif`). QA-052 and QA-053 were fixed by passing the last full question on follow-ups. |
| Rows misread | gpt-oss-20b on QA-016 (quality sheet) listed only Vettel; gpt-oss-120b and Qwen listed Vettel and Verstappen (collision) from the same rows. | The model dropped the second row of a two-row list. | **Not caught automatically**: the harness checks the first row's name only. Found in the manual review; the prompt already asks for every matching row. |
| Hallucination | Qwen on QA-014 (quality sheet) wrote "Lew Hamilton", "SilverStone" and "Gran Prix", then looped re-printing a corrupted copy of the JSON until it ran out of tokens. Both gpt-oss models answered correctly from the same rows. | The model reasoned in its answer and lost track of the evidence. | **Fixed**: `llm.degenerate()` rejects an answer that loops, echoes the JSON or "re-reads" itself, and the user gets the direct reading of the rows. Tested on all 231 saved answers: it flags only this one. |
| Hallucination (scope) | Qwen on QA-021: "88 pole positions before 2020 (covering the period from 1950 to 2019)". | 1950 is the template's default start year from the parameters in the prompt, not a fact about Hamilton. | **Fixed in the prompt**: template names, parameter names and default year bounds are marked as internal. |
| Evaluation error | The LLM benchmark first reported 19 unsupported numbers. | All 19 were checker mistakes: years repeated from the question (QA-013 "2019 German Grand Prix", QA-031 "2020 → 2021") and Qwen's `Name: 5` pit-stop list, which the checker only read in the `Name – 5` form. | **Fixed in `eval/benchmark_llm.py`**, re-checked against injected errors (987, a wrong stop count, a wrong year, 454 for 433), which are still caught. The refusal checker missed 4 real refusals ("I don't have enough information", "out of scope") and was fixed the same way: 26/30 → 30/30. |

## Prediction cases and the explanation package

All 8 prediction cases pass, with at least one predicted podium and one predicted non-podium. PR-07 (Verstappen
starting 20th with no qualifying time) scores 0.506, below the PR-01 score of 0.953 as required and just below the
decision threshold of 0.671. PR-06 (Alonso starting 5th) scores 0.683, a borderline podium. The merged package for
the explanation was run live against the graph for 7 cases, and every consistency check passed: SHAP present, graph
facts before the race date, graph grid equal to the model grid, and a driver form window equal to the model's.

Two problems were found and fixed in the package. The pre-race fact for driver form looked at the last 5 races while
the model's form features use the last 10, so a SHAP contribution and its graph fact described different periods;
the window is now 10 and the package checks that it matches. For a what-if input, the entry fact still showed the
stored grid (P1) while the model scored P20; the package now rewrites the entry fact with the scored values. Neither
change altered a prediction.

All 21 live explanations (7 cases × 3 models) pass the fidelity check: the four sections are present, every one of
the 6 SHAP features in the prompt is named, no number is missing from the context, every matching graph fact is
quoted, and no causal wording is used.

For context, a global SHAP run on 400 held-out races from 2022 to 2024 puts about 51% of the model's total effect on
starting position, 19% on driver form and record, 17% on team form and standing, 7% on the qualifying gap and 6% on
race context. This describes what the model relies on, not what wins races.

## Remaining limitations

* The automatic answer checks look at numbers and the first row's name. A dropped second row (QA-016) or a wrong
  word is only found by reading the answers, which is why the quality sheet is scored by hand.
* The quality sheet answers were generated before the prompt fix, so they still show Qwen's missing scope lines and
  the QA-014 loop. They are kept as the record of that run.
* The model score is not a calibrated probability, because the model was trained with up-weighted podiums. When an
  input is missing, its SHAP effect comes from the imputer, and the explanation prompt says so.
* The graph gives Verstappen 530 points in 2023 against 575 officially, because `Create_kg.py` does not load sprint
  results. Every answer states this scope.
* Groq's free tier rate-limits bursts, so measured latencies include retries; Qwen hit its limit during the quality
  sheet and needed a second run.

## Evidence

`eval/results/`: `qa_results_baseline.json`, `qa_results_after.json`, `qa_results_final.json`, `qa_results_llm.json`,
the matching `error_analysis_*.md`, `qa_results_misread.json`, `qa_results_halluc.json`, `prediction_results.json`,
`benchmark_llm_before.*`, `benchmark_llm.*`, `benchmark_before_after.md`, `benchmark_llm_coverage.*` and
`quality_sheet.csv`. The LLM results are written up in `eval/llm_evaluation.md`.
