# Milestone 3: Graph-RAG F1 Assistant

A chat assistant that answers Formula 1 questions **only from the Milestone 2 Neo4j knowledge graph**, compares two
LLMs side by side on the same retrieved rows, and runs the **saved Milestone 1 podium model** with a live SHAP/LIME
explanation.

## Architecture

```mermaid
flowchart LR
    U([User message]) --> NLU["nlu/<br/>classify(msg): rules → MiniLM embedding<br/>extract(msg): drivers, teams, circuits,<br/>races, seasons, ranges (rapidfuzz)"]
    NLU --> S["app/session.py — ChatSession<br/>entity cache · follow-ups · he/they<br/>clarifying questions (same thread)"]
    S -- out_of_scope --> R1([Refusal, no query, no trace,<br/>cache kept])
    S -- ambiguous / missing slot --> C([Clarifying question;<br/>the reply fills the slot])
    S -- 8 question intents --> RET["retrieval/retrieve.py<br/>choose 1 of 32 parameterised<br/>Cypher templates"]
    RET <--> KG[("Neo4j<br/>Milestone 2 graph<br/>schema unchanged")]
    RET -- rows = [] --> ND(["'The knowledge graph has<br/>no data for that question'"])
    RET -- rows, graph --> LLM["llm/answer()<br/>persona · context (question, intent,<br/>entities, rows) · task<br/>model A and model B (Groq)"]
    LLM -- API failure --> FB(["'API connection error'<br/>+ direct reading of the rows"])
    S -- predict_podium --> PV
    LLM --> UI["app/streamlit_app.py<br/>chat · side-by-side answers ·<br/>trace: intent, entities, Cypher,<br/>params, rows, subgraph"]
    PV["Prediction view<br/>pre-filled from chat or manual form<br/>validated, data-justified ranges"] --> PRED["prediction/<br/>Milestone 1 features (leakage rules)<br/>saved pipeline (.joblib) + threshold<br/>live SHAP (+ LIME)"]
    PRED --> FACTS["retrieval/prerace_facts.py<br/>graph facts strictly before the race"]
    FACTS <--> KG
    PRED --> EXP["llm/explain()<br/>prompt_block only<br/>(never the actual finish)"]
    EXP --> UI
    UI --> LOG[("logs/turns.jsonl<br/>one line per turn")]
```

| Stage | Owner | Module | Interface |
| --- | --- | --- | --- |
| Intent + entities | M1 | `nlu/` | `classify(msg)`, `extract(msg, intent)`, `missing_question`, `to_params` |
| Session cache, clarification | M4 | `app/session.py` | `ChatSession(retrieve_fn).handle(msg) -> turn` |
| Cypher templates, retrieval | M2 | `retrieval/` | `retrieve(intent, entities, message, session) -> {cypher, params, rows, graph}` |
| Prediction + SHAP | M2 | `prediction/` | `predict(features) -> {probability, class, shap}`, `build_explanation_package` |
| Grounded answer / explanation | M3 | `llm/` | `answer(model, question, intent, entities, rows) -> {text, latency, tokens}`, `explain(model, pkg)` |
| Orchestration, UI, log | M4 | `app/assistant.py`, `app/streamlit_app.py`, `app/turn_log.py` | `Assistant().chat(msg, models)` |

## How to run

From `Milestone3/` (Python 3.11+; tested with 3.12 and 3.13). `scikit-learn` is pinned to 1.6.1 so the saved
Milestone 1 model loads exactly as it was trained.

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp retrieval/config.example.txt retrieval/config.txt   # set URI / USERNAME / PASSWORD
cp .env.example .env                                   # set GROQ_API_KEY=...
streamlit run app/streamlit_app.py                     # opens http://localhost:8501
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy retrieval\config.example.txt retrieval\config.txt     # set the Neo4j URI / USERNAME / PASSWORD
copy .env.example .env                                     # set GROQ_API_KEY=...
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

* **Neo4j**: start the Milestone 2 database (Neo4j Desktop). If it is empty, build it once with
  `python retrieval/Create_kg.py` (the CSVs are in `retrieval/`). The schema is the Milestone 2 schema, unchanged;
  Milestone 3 only reads it with parameterised Cypher, nothing is written.
  `DATABASE=` in `config.txt` is optional: leave it out to use the server's default database. On Neo4j Aura the
  database is named after the instance (the `<instance-id>` in its URI), not `neo4j`, so `DATABASE=neo4j` fails there with
  "database does not exist". Free Aura instances pause after a few days unused: resume them in the Aura console.
* **Groq key**: in `.env` or `.streamlit/secrets.toml` (`GROQ_API_KEY = "..."`). Both files are git-ignored. Without a
  key the app still runs: every answer shows `API connection error` followed by a direct reading of the rows.
* `python -m llm.verify_models` lists which configured model ids the key can reach.
* The first chat message that the rules cannot classify downloads `all-MiniLM-L6-v2` (about 90 MB).

## Using the app

**Look and feel.** The header shows the animated podium logo with the tagline *"Lights out and away we go! What do
you want to know about Formula 1?"*. User messages sit on the right (blue, user icon), assistant messages on the left
(red, animated helmet), with a gap between turns. While an answer is being built, the assistant's bubble shows a
spinner: *"Checking the knowledge graph and asking both models…"*. Images live in `app/assets/`.

**Chat view.** Pick model A and model B in the sidebar; each answer is labelled with its model id, latency and
tokens. *Show retrieval trace* opens, per answer, the intent, the entities after the cache, the Cypher with its
parameters, the raw rows, and, for templates that return a subgraph, a drawing plus node table, edge table and
statements such as `(Result)-[:BY_DRIVER]->(Driver)`. Out-of-scope questions get a refusal and no trace.

**Session cache** (shown live in the sidebar):

| You type | What happens |
| --- | --- |
| "How many podiums did Leclerc get in 2022?" → "And in 2020?" | same intent, season replaced |
| → "What about Norris?" | driver replaced (in a head-to-head: the second driver) |
| → "How many poles did he get in 2021?" | new intent, "he" = cached driver |
| "Who won the 2019 German GP?" → "And in 2018?" | the cached race moves to the 2018 German GP |
| "Who won the 2022 Champions League?" | refusal; the cache is not cleared |
| "Points of Schumacher in 2005?" → "Michael" / "the first one" | clarifying question, the reply fills the slot |
| "Predict Norris starting from 5th" → "the 2021 Italian GP" | missing race asked; prediction view opens with grid 5 |

**Prediction view.** Opened from a `predict_podium` message (pre-filled) or used as a form. Gray placeholders are
defaults from the data (stored grid, qualifying, team); typing a value overrides them. Ranges come from the training
tables: grid 0–34 (0 = pit-lane start), qualifying position 1–28, lap times 0:53.377–1:39.994 (m:ss.sss). A missing
or invalid value (no grid, out-of-range number, malformed time, Q3 without Q2, times without a position) is
**refused before the model runs**, so no probability is shown. A valid entry shows the model score, the validation
threshold, the class, the actual finish when the race is in the data (display only, never in the prompt), a SHAP
bar chart and table, an optional LIME chart, and the LLM explanation beside them.

## How the prediction features are computed

`prediction/predict.py:prerace_features` adds the entry (driver, team, grid, qualifying) to the Milestone 1 tables
with a placeholder outcome, **after removing any stored result of that driver in that race**, and calls the
Milestone 1 `build_modeling_table` (copied unchanged into `prediction/features.py`). Form, standings and circuit
history therefore use earlier races/rounds only, exactly as in training. The saved pipeline
(`results/logreg_model.joblib`, threshold from `results/final_model.json`) is loaded with joblib and never refitted;
`predict.verify_model()` checks that it still reproduces its saved predictions. SHAP uses the saved 100-row
hybrid-era background. The pre-race graph facts in the explanation come from races strictly before the scored race.

## What is refused

* anything the graph does not hold: salaries, tyres, weather, lap-by-lap times, sprints, news, opinions,
  "greatest ever", and anything not about F1 (refusal, no query, no trace);
* an ambiguous or missing name, race or season: a clarifying question instead of a guess;
* an empty result: "The knowledge graph has no data for that question" (the LLM is not asked to fill it);
* a prediction with missing or invalid inputs: no probability;
* an LLM failure, or an answer that loops or re-prints the rows: "API connection error" and a direct reading of the
  rows, never an invented answer.

## Log

Every turn appends one JSON line to `logs/turns.jsonl` (git-ignored): message, classifier label, intent, entities,
cache, template, Cypher, params, rows, and for each model the prompt, answer, model id, latency and tokens.
Prediction turns log the inputs, score, class, contributions and the explanation call.

## Tests and evaluation

Start the Milestone 2 Neo4j database first; tests that need it are skipped when it is not running.

```bash
python -m pytest -q tests                                    # unit tests: NLU, session cache, LLM prompts/client, prediction
python -m pytest -q tests/test_streamlit_app.py              # the app itself, headless: chat, cache, refusal, no-data,
                                                             # subgraph, log, API failure, prediction view (live LLM calls)
python eval/run_testsets.py --validate                       # checks the QA / prediction test-set files
python eval/run_testsets.py                                  # QA set through the app's ChatSession + prediction cases
python check_package.py                                      # prediction packages + two live explanations
python eval/eval_intents.py                                  # intent classifiers: accuracy + confusion matrices
python -m llm.verify_models                                  # which configured model ids the key can reach
python eval/benchmark_llm.py --run-full                      # LLM comparison, zero-shot vs few-shot (needs the key)
python eval/compare_benchmark.py                             # before/after table for the LLM prompt change
python eval/benchmark_llm_coverage.py                        # out-of-scope refusal + explanation fidelity, 3 models
python eval/error_analysis.py eval/results/qa_results_llm.json  # failures by stage (after run_testsets.py --llm ...)
python eval/quality_sheet.py                                 # 40 answers per model for the two-rater sheet
```

Windows: the same commands with `.venv\Scripts\python.exe` in place of `python`:

```powershell
.venv\Scripts\python.exe -m pytest -q tests                  # NLU, session cache, LLM prompts/client, prediction package
.venv\Scripts\python.exe eval\run_testsets.py --validate     # checks the QA / prediction test-set files
.venv\Scripts\python.exe eval\run_testsets.py                # QA set through the app's ChatSession + prediction cases (needs Neo4j)
.venv\Scripts\python.exe eval\eval_intents.py                # intent classifiers: accuracy + confusion matrices
.venv\Scripts\python.exe eval\benchmark_llm.py --run-full    # LLM comparison, zero-shot vs few-shot (needs the key)
.venv\Scripts\python.exe eval\compare_benchmark.py           # before/after table for the LLM prompt change
.venv\Scripts\python.exe eval\benchmark_llm_coverage.py      # out-of-scope refusal + explanation fidelity
.venv\Scripts\python.exe eval\quality_sheet.py               # 40 answers per model for the two-rater sheet
```

`eval/run_testsets.py` drives the same `ChatSession` the app uses, so the QA results measure the deployed flow.
With `--llm llm.eval_adapter:answer_for_eval` it also scores the real model's answers (rows misread, hallucination).
The write-ups are `eval/task_f_error_analysis.md` (error analysis) and `eval/llm_evaluation.md` (LLM comparison,
zero-shot vs few-shot, before and after, quality sheet).

### Latest results

| Check | Result |
| --- | --- |
| Tests (`pytest tests`) | **118 passed**: 107 unit tests + 11 headless Streamlit app tests (`tests/test_streamlit_app.py`) |
| QA test set (through the app's session, live Neo4j) | **69/69** (58/69 at the 28 Nov baseline): standard 32/32 (all 32 templates), empty result 8/8, ambiguous 9/9, follow-up 6/6, out of scope 10/10, missing entity 4/4 |
| QA test set with the real LLM (`--llm`, gpt-oss-20b) | **69/69**: 0 rows misread, 0 hallucinations |
| Prediction cases | **8/8**: predicted podium and non-podium both covered; invalid input refused |
| Model guard | the loaded model reproduces its saved Milestone 1 predictions |
| Explanation packages | every check true (SHAP present, graph facts before the race date, grid and form window match the model) |
| Live explanations | no API error; the actual finish is never in the prompt; four sections, no causal wording |
| Intent classification (70 labelled questions) | rules 94.3%, embedding 85.7%, **hybrid 95.7%** (deployed); see `README_member1.md` |
| LLM comparison (10 cases × 3 models × 2 styles) | **60/60 correct**, 0 unsupported numbers, 0 missing values; scope stated 42/60 → **60/60** and internal names 3 → 0 after the prompt fix |
| Out-of-scope refusal / explanation fidelity | **30/30** refused; **21/21** explanations pass (4 sections, all 6 SHAP features named, no invented number, no causal wording) |
| LLM models | `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b` |

## Report

The final report is `report.pdf` in this folder: architecture, the 10 question types with example results, the
intent comparison with confusion matrices, the LLM comparison, zero-shot vs few-shot, the qualitative sheet, error
analysis, the before-and-after note, improvements and remaining limitations. The detailed write-ups behind it are
`README_member1.md`, `eval/task_f_error_analysis.md` and `eval/llm_evaluation.md`.

## Folders

| Path | Contents |
| --- | --- |
| `nlu/` | intent classifiers (rules, embedding, hybrid) and entity extraction — see `README_member1.md` |
| `retrieval/` | Cypher templates, `retrieve()`, pre-race graph facts, the graph loader and CSVs |
| `prediction/` | feature builder, prediction + SHAP/LIME, explanation package |
| `llm/` | prompts, Groq client, fallback reading, model config — see `llm/CONTRACT.md` |
| `app/` | session cache, orchestration, Streamlit app, turn log; `app/assets/` holds the logo and avatars |
| `eval/` | test sets, evaluation scripts, results |
| `tests/` | unit tests and `test_streamlit_app.py` (the app, headless) |
| `clean/`, `results/`, `data/` | Milestone 1 tables, saved models and the NLU lookup CSVs |
