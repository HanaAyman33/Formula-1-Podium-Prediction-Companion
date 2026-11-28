# Task F: Error analysis

## Setup

The QA set has 69 items: 32 standard, 8 empty-result, 9 ambiguous, 6 follow-up, 10 out-of-scope and 4 missing-entity. No answers are typed by hand. For each item, `run_testsets.py` runs the gold template against Neo4j at evaluation time and compares the rows the pipeline returned with it. The pipeline under test is classify, extract, merge with the session cache, clarify, then retrieve. Each failure is assigned to the first stage that fails.

## Results

The baseline run passed 58/69 (84%). After fixing the retrieval keyword matching and passing the last full question on follow-up turns, it passed 61/69 (88%). All ambiguous, empty-result, out-of-scope and missing-entity items pass. The remaining 8 failures are in the intent classifier and entity extraction (Member 1's code). The 8 prediction cases pass 8/8.

| Stage | Baseline → after | Example | Root cause | Fix |
| --- | --- | --- | --- | --- |
| Intent | 5 → 5 | QA-016 "Who retired from the 2021 British Grand Prix and why?" was labelled `constructor_stats`, not `race_result`. | In the rules classifier, `retire` (3 points) outweighs the race entity (1 point). | Weight `retire` lower when a race is named, or add a `who retired` pattern to `race_result`. |
| Entity | 3 → 3 | QA-014 "Who won at Silverstone in 2020?" got "Which race do you mean?". | Silverstone held two races in 2020, so no `race_id` resolves, and `REQUIRED['race_result']` needs one. | Accept circuit + year for `race_result`. |
| Query | 3 → 0 | QA-011 "Who outqualified the other more often, Lando Norris or Daniel Ricciardo?" ran `finish_ahead` instead of `qualifying_battle`. | `\bqualif` does not match "outqualified". | Match `outqualif` (applied). QA-052 and QA-053 were fixed by passing the last full question on follow-ups. |
| Rows misread | not tested with the real model | Injected fault (stand-in answer function): the answer to QA-001 omitted the headline value 530. | Detected: "answer lacks \[530.0\]". | Run with the real answer function. |
| Hallucination | not tested with the real model | Injected fault: the answer to QA-001 added "987 thousand fans", and the answer to QA-033 (no data) gave a number instead of the no-data message. | Both detected by the test harness. | Run with the real answer function. |

## Notes

- The rows-misread and hallucination examples come from stand-in answer functions that inject the fault. They show that the test harness catches these errors, not that the language model makes them.
- The graph gives Verstappen 530 points in 2023 against 575 officially. `Create_kg.py` does not load sprint results, which explains the difference.
- In the prediction cases, PR-07 (Verstappen starting 20th) scores 0.506, just below the podium threshold.

## Evidence

Files in `eval/results/`: `qa_results_baseline.json`, `qa_results_after.json`, `error_analysis_baseline.md`, `error_analysis_after.md`, `qa_results_misread.json`, `qa_results_halluc.json` and `prediction_results.json`.
