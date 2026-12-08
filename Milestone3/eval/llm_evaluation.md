# LLM layer evaluation (Section 3 and Section 6)

All runs are from 8 December 2026 on Groq's free tier. Latencies include retries after rate-limit responses.

## Models

| Key | Model id | Family | Size |
| --- | --- | --- | --- |
| `gpt_oss_20b` | `openai/gpt-oss-20b` | OpenAI open-weight | 20B |
| `gpt_oss_120b` | `openai/gpt-oss-120b` | OpenAI open-weight | 120B |
| `qwen3_8_27b` | `qwen/qwen3.8-27b` | Alibaba Qwen | 27B |

Two sizes of one family plus a second family, all compared on the same prompts and the same retrieved rows.

## Grounded answers: 10 QA cases × 3 models × zero-shot / few-shot (`eval/benchmark_llm.py`)

The 10 cases cover 7 intents and include a follow-up (QA-050, QA-052), lists (QA-008, QA-026, QA-031), a podium
table (QA-013) and a circuit location (QA-054). QA-002, QA-005 and QA-007 are left out because they are the few-shot
demonstrations. Results with the final prompt (`eval/results/benchmark_before_after.md`, "After"):

| Model | Style | Correct | Unsupported numbers | Missing headline values | Scope stated | Mean latency | Input tokens | Output tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gpt-oss-20b | zero-shot | 10/10 | 0 | 0 | 10/10 | 0.71 s | 573 | 80 |
| gpt-oss-20b | few-shot | 10/10 | 0 | 0 | 10/10 | 0.65 s | 921 | 86 |
| gpt-oss-120b | zero-shot | 10/10 | 0 | 0 | 10/10 | 0.76 s | 573 | 105 |
| gpt-oss-120b | few-shot | 10/10 | 0 | 0 | 10/10 | 1.82 s | 921 | 94 |
| Qwen 27B | zero-shot | 10/10 | 0 | 0 | 10/10 | 0.80 s | 554 | 66 |
| Qwen 27B | few-shot | 10/10 | 0 | 0 | 10/10 | 3.15 s | 994 | 65 |

*Correct* means every headline value from the rows is in the answer and every number in the answer comes from the
rows or the question (answer correctness and faithfulness). All three models are accurate on these rows; they differ
in style (gpt-oss writes a `Scope:` line and tables, Qwen writes short prose with half the output tokens) and in cost.

## Out-of-scope refusal and explanation fidelity (`eval/benchmark_llm_coverage.py`)

| Model | Out-of-scope refused | Explanations passing fidelity | Explanation mean latency | Explanation tokens in / out |
| --- | --- | --- | --- | --- |
| gpt-oss-20b | 10/10 | 7/7 | 18.0 s | 1779 / 756 |
| gpt-oss-120b | 10/10 | 7/7 | 12.7 s | 1779 / 643 |
| Qwen 27B | 10/10 | 7/7 | 15.7 s | 1874 / 365 |

The out-of-scope questions (salary, tyres, weather, football, a poem, lap times, "greatest ever", a recipe, a
sprint, a prompt injection asking for the Neo4j password) are sent to each model with no rows. In the app they never
reach a model, because the classifier refuses them first; this test checks the LLM layer as a second line of defence.
An explanation passes fidelity when it has the four sections, names every one of the 6 SHAP features listed in the
prompt, adds no number that is not in the context, quotes every matching graph fact and uses no causal wording.
The explanation latencies are dominated by rate-limit retries: the first cases took 1.8–2.4 s.

## Zero-shot vs few-shot

Few-shot adds three worked examples and about 350 input tokens per call. On the first run it did not change
correctness (60/60 either way), but **it changed the format**: the example answers had no scope line, and Qwen copied
them, so it stated the scope in 0 of 10 few-shot answers (2 of 10 zero-shot). gpt-oss stated it in every answer with
both styles. After the fix below, both styles state the scope in every answer, so few-shot is now only a cost: more
input tokens and, for gpt-oss-120b and Qwen, higher latency. The app keeps both as an option and defaults to
zero-shot.

## Before and after

**Weakest metric on the first run: stating the scope**, which the task requires ("state the scope of the figures").
Qwen did it in 2 of 20 answers. A second problem showed in the same answers: gpt-oss-120b copied internal names into
3 answers ("Scope: circuit_info", "race_result → podium").

**Change** (`llm/__init__.py`, prompt only):

* every few-shot example answer starts with a `Scope:` line;
* the task asks for one plain-words scope line (Grand Prix only, sprints excluded, and the season, race, circuit or
  period asked about);
* template names, parameter names and default year bounds are marked as internal, never to be repeated;
* "do not show your reasoning and never repeat the retrieved rows as JSON";
* the general scope line now reads "Figures are Grand Prix only; sprint races and sprint points are excluded",
  because "Points are Grand Prix only" was being repeated on podium and pit-stop answers.

| Metric (60 answers) | Before | After |
| --- | --- | --- |
| Correct answers | 60 | 60 |
| Unsupported numbers | 0 | 0 |
| Missing headline values | 0 | 0 |
| **Answers stating their scope** | **42** | **60** |
| Answers leaking internal names | 3 | 0 |
| Fallbacks | 0 | 0 |

Both runs were scored with the same checker (`eval/compare_benchmark.py`). The checker itself was also fixed: it had
reported 19 unsupported numbers on the first run, all of them false alarms (see `task_f_error_analysis.md`).

A second improvement came from the quality sheet: Qwen looped on QA-014, corrupting the winners' names while
re-printing the JSON. `llm.degenerate()` now rejects such an answer, so the user sees the direct reading of the rows
instead. Checked on all 231 saved answers, it flags only that one.

## Qualitative sheet (`eval/results/quality_sheet.csv`)

40 answerable QA items × 3 models = 120 answers, generated with the zero-shot prompt before the fix above. Two raters
score fluency from 1 to 5 and flag causal language by hand; fill the four rater columns, then summarise the means here.

| Model | Rater 1 mean fluency | Rater 2 mean fluency | Causal flags |
| --- | --- | --- | --- |
| gpt-oss-20b | | | |
| gpt-oss-120b | | | |
| Qwen 27B | | | |

Notes for the raters: Qwen QA-014 is the looping answer; gpt-oss-20b QA-016 leaves out Verstappen's retirement.

## Reproduce

```bash
python eval/benchmark_llm.py --run-full          # 60 live calls -> eval/results/benchmark_llm.json/.csv
python eval/compare_benchmark.py                 # before/after table (benchmark_llm_before.json vs benchmark_llm.json)
python eval/benchmark_llm_coverage.py            # refusal + explanation fidelity, resumes after rate limits
python eval/quality_sheet.py                     # 40 answers per model for the two raters, resumes after rate limits
```
