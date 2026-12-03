# LLM layer contract (Member 3 / Member 4 handoff)

All imports work headless; there is no Streamlit dependency. `answer()` uses only the caller's retrieved `rows` as factual context. The LLM does not write Cypher or fill gaps. Graph-answer prompts have explicit PERSONA, CONTEXT, and TASK sections. The context includes the requested scope and a JSON rendering of retrieved rows; rows remain unchanged and are the only factual evidence. Empty rows short-circuit before prompt construction. Temperature is zero. `GROQ_API_KEY` is read from the process environment or `.env`; no credentials belong in source, logs, or this document.

The configured models, verified against Groq's models endpoint on 2 Dec 2026, are `gpt_oss_20b` (`openai/gpt-oss-20b`), `gpt_oss_120b` (`openai/gpt-oss-120b`), and `qwen3_8_27b` (`qwen/qwen3.8-27b`). `allam_2_7b` (`allam-2-7b`) is listed as disabled. The former candidates `llama-3.1-8b-instant`, `llama-3.3-70b-versatile`, and `qwen/qwen3-32b` were unavailable in that check. Run `python -m llm.verify_models` to compare configured IDs with the live catalog.

`llm.client` removes any `<think>...</think>` content and ignores provider reasoning fields before returning text; line breaks are kept (Markdown lists/tables and the four explanation sections need them), only runs of spaces and 3+ blank lines are collapsed. `reasoning_effort=low` is sent to gpt-oss models only; Qwen models get `reasoning_format=hidden` without `reasoning_effort`. Failures are logged as `API connection error (category=..., attempt n, ExceptionClass)` without the provider message. If nothing remains after filtering, the call is treated as an API error and the normal row-based fallback is used. Token counts remain the values returned by the API, including tokens used for reasoning. The completion limit is 4096 tokens to leave room for reasoning and visible output.

## `answer()`

```python
answer(model_key, question, intent, entities, rows, scope_note="", prompt_style="zero_shot") -> dict
```

Returns exactly these keys: `text` (generated answer, or deterministic retrieved-row reading on API failure), `ui_text` (same as `text` on success; exactly `API connection error` on failure), `error` (bool), `used_fallback` (bool), `model` (resolved provider model ID), `latency` (seconds), `tokens` (`{"input": int, "output": int}`), and `prompt` (the full request prompt; empty for the empty-row short circuit). Empty `rows` return exactly `The knowledge graph has no data for that question`, zero tokens, and make no API call. API failure is represented internally as one error flag; no provider exception or stack trace is shown to users. `zero_shot` has no demonstrations. `few_shot` adds the same three verified examples (QA-002, QA-005, QA-007) as labeled demonstrations placed before the CONTEXT section, which then labels its contents `Current question` and `Current retrieved rows`. These demonstration rows and answers are the verified values supplied in the Milestone 3 task specification; they are not merged with current evidence. Unknown styles raise `ValueError`.

## Retrieval interface

`retrieval.retrieve.retrieve(intent, entities, message="", session=None, template=None)` returns a dict with `status` (`ok`, `empty`, `missing_entities`, `unsupported_intent`, or `error`), `empty` (bool), `message`, `template` (`intent.name`), `cypher`, `params`, `rows` (list of dicts), and `graph`. `graph` is `{"kind":"graph","nodes":[],"edges":[],"statements":[]}` for graph answers; `{"kind":"value","column":...,"value":...}` for headline values; `{"kind":"value","column":None,"value":{...}}` for a single non-headline row; `{"kind":"table"}` for other nonempty results; otherwise `None`. Empty retrieval rows are `[]` and message is `The knowledge graph has no data for that question.` (with a final period; the LLM's required empty message has no period).

Rows are dicts keyed by the returned columns. Template columns, from `retrieval/cypher_templates.py`:

| Template | Columns |
|---|---|
| driver_stats.season_points | driver, season, points, races_entered |
| driver_stats.season_wins_podiums | driver, season, wins, podiums, races_entered |
| driver_stats.career_podiums | driver, wins, podiums, races_entered, first_season, last_season |
| driver_stats.avg_finish_at_circuit | driver, circuit, avg_classified_finish, races_entered, classified_finishes, best_finish |
| constructor_stats.season_points | constructor, season, points, races |
| constructor_stats.season_wins_podiums | constructor, season, races_won, podium_finishes, races |
| constructor_stats.reliability | constructor, entries, classified_finishes, retirements, mechanical_retirements, finish_rate_pct |
| constructor_stats.season_drivers | driver, points, races |
| head_to_head.finish_ahead | driver_a, driver_b, shared_races, a_finished_ahead, b_finished_ahead |
| head_to_head.points_comparison | driver_a, driver_b, shared_races, points_a, points_b |
| head_to_head.qualifying_battle | driver_a, driver_b, shared_sessions, a_qualified_ahead, b_qualified_ahead |
| head_to_head.at_circuit | driver_a, driver_b, circuit, shared_races, a_finished_ahead, b_finished_ahead |
| race_result.podium | race, year, date, position, driver, constructor |
| race_result.winner_by_circuit_year | race, date, circuit, winner, constructor |
| race_result.fastest_lap | race, year, driver, fastest_lap_time, fastest_lap_speed, lap_number |
| race_result.retirements | driver, constructor, reason, laps_completed |
| circuit_info.location | circuit, location, country, latitude, longitude, altitude_m |
| circuit_info.races_held | circuit, races_held, first_year, last_year |
| circuit_info.most_wins | circuit, driver, wins |
| circuit_info.circuits_in_country | circuit, location, races_held |
| qualifying.pole_count | driver, poles, first_pole_year, last_pole_year |
| qualifying.pole_sitter | race, year, driver, constructor, q1, q2, q3 |
| qualifying.q3_appearances | driver, season, q3_appearances, qualifying_sessions |
| qualifying.grid_gains | race, driver, grid, finish, places_gained |
| pit_stops.fastest_in_race | race, driver, stop_number, lap, duration, milliseconds |
| pit_stops.stops_per_driver | race, driver, stops |
| pit_stops.driver_avg_season | driver, season, stops, avg_seconds, median_seconds, fastest_seconds |
| pit_stops.fastest_in_season | race, driver, lap, duration, milliseconds |
| season_history.points_leader | season, driver, points, wins |
| season_history.drivers_in_season | season, drivers |
| season_history.team_changes | driver, teams_in_year_a, teams_in_year_b |
| season_history.calendar | race, rel, year, round, circuit |

## Prediction path

```python
explain(model_key, pkg, prompt_style="zero_shot") -> dict
```

It returns the same eight keys and failure semantics as `answer()`. The Member 3 answer function must use only `pkg["prompt_block"]`; its contents are inserted verbatim between the persona and task line. It never reads `pkg["display"]` or any other `display.*` value. Both styles keep this path context-only: `pkg["prompt_block"]` is the sole context and QA demonstrations are not inserted, so no unrelated graph facts enter a prediction explanation. Prediction fallback reads only the up/down feature contribution lines in `prompt_block`.

`prediction.explanation_package.merge_package()` builds these top-level package keys: `race_id`, `driver_id`, `constructor_id`, `cutoff_date`, `entry`, `prediction`, `contributions`, `global_context`, `facts`, `queries`, `prompt_block`, `display`, `checks`.

| `pkg["display"]` field | Classification | Use |
|---|---|---|
| `actual_finish` | UI only (prediction view) | Observed race finish; never send to LLM or include in prompt/logged prompt. |

**Member 4 prediction view handoff:** use `pkg["prediction"]` for `probability`, `threshold`, `predicted_podium`, `class`, and `missing_features`; use `pkg["contributions"]` for the up/down SHAP feature values; use `pkg["global_context"]` for model-wide context; use `pkg["display"]["actual_finish"]` only to show the observed finish in the UI. Member 3 receives only `pkg["prompt_block"]`.

The prediction uses 29 features (from `clean/feature_config.json`): `grid_clean`, `pole`, `pit_lane_start`, `front_row`, `team_best_grid`, `grid_vs_team`, `quali_pos`, `quali_gap_pct`, `q1_gap_pct`, `grid_minus_quali`, `drv_podium_rate_w10`, `drv_finish_rel_w10`, `drv_career_starts`, `drv_career_podium_rate`, `team_podium_rate_w10`, `team_finish_rel_w10`, `drv_champ_pos_prev`, `drv_pts_share_prev`, `drv_wins_prev`, `con_champ_pos_prev`, `con_pts_share_prev`, `con_wins_prev`, `drv_circuit_prev_starts`, `drv_circuit_prev_podiums`, `circuit_front_row_podium_rate`, `field_size`, `season_progress`, `age`, `home_race`. `predict(features, race_id=None, driver_id=None, k=3, n_perm=6, lime=False)` returns `probability`, `threshold`, `predicted_podium`, `class`, `missing_features`, `shap` (`base_value`, `top_positive`, `top_negative`), and `actual_finish`. The package builder copies top positive/negative SHAP items into `contributions.up/down`, and builds pre-race graph facts into the `PRE-RACE FACTS` portion of `prompt_block`.

`prompt_block` is the complete allowed context and contains the model score, feature contributions, global context, and strictly pre-race graph facts. It does not contain `actual_finish`, actual position, or the scored race's outcome. Literal example blocks are produced at runtime from live model/graph data and are intentionally not copied into this stable contract.

## Evaluator handoff

`eval/run_testsets.py` drives Member 4's `app.session.ChatSession` (the same object as the app). `--llm module:function` imports a callable with signature `fn(question, retrieval_dict) -> str`. It passes the last turn's retrieval object, then scores the returned string. This is incompatible with the app-facing `answer()` signature above. For the evaluator, use a tiny adapter that extracts `intent`, `entities`, and `rows`, calls `answer(...)`, and returns its `text` field. There is no evaluator call to `answer()` directly today. Example invocation from `Milestone3/`: `python eval/run_testsets.py --qa-only --llm llm.eval_adapter:answer_for_eval`.

## Credentials and model availability

Neo4j reads `retrieval/config.txt` through `retrieval/Create_kg.py:read_config()`, one `KEY=VALUE` per line (`URI`, `USERNAME`, `PASSWORD`, optional `DATABASE`). The local file is ignored by Git. `retrieval/config.example.txt` uses placeholders only. Groq candidate IDs in `llm/config.py` require live verification with `python -m llm.verify_models`; this checks the Groq models endpoint when a key is available and prints model IDs/status only.


## LLM benchmark

Run from `Milestone3/` with Python 3.12: `.venv312\Scripts\python.exe eval\benchmark_llm.py --dry-run`. The dry run resolves the ten selected QA gold templates through Neo4j, builds prompts, writes JSON/CSV, and makes zero Groq inference calls. Select cases/models with `--cases QA-001,QA-008` and `--models gpt_oss_20b,qwen3_8_27b`. A single live combination requires `--run --case QA-001 --model gpt_oss_20b --style zero_shot`. The complete 60-call experiment requires the explicit `--run-full` option. Benchmark output is written to `eval/results/benchmark_llm.json` and `.csv`; these outputs are not committed or prepopulated with fabricated results.

Automated metrics include successful responses and API failures (from returned error status), fallback rate, per-call latency and token usage, finish reason, unsupported numerical claims (numbers absent from rows and original turns), missing headline values present in retrieved rows, and numeric grounding against those rows. These are mechanical checks, not qualitative assessment; answer clarity, completeness, and whether a claim is semantically supported still require manual review. A failed live response is labeled from the API result; no injected-fault examples are counted as benchmark failures.

`eval/quality_sheet.py` runs 40 answerable QA rows per selected model, prints live answers, checkpoints successful API responses, and resumes from the first missing case. It does not include fallback text as a model answer. `eval/results/quality_sheet.csv` has blank fields for two raters to score fluency (1–5) and flag causal language. Run it after `eval/run_testsets.py` has produced at least 40 answerable rows: `python eval/quality_sheet.py`.

`eval/benchmark_llm_coverage.py` compares the enabled models on the ten behavioral out-of-scope QA cases and seven valid live prediction packages. It records only live model outputs, reports refusal by a phrase heuristic, and checks explanation section presence, unsupported numbers, graph-evidence matching, and causal wording. The CSV leaves correctness, faithfulness, and explanation-fidelity fields for review. API errors are recorded as `API connection error` and are not scored as model responses.
