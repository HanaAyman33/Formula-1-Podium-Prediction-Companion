# Task F: error analysis

Run at 2026-11-28 20:10:52 · follow-up message mode: current

**58/69 QA items passed, 11 failed.**

| stage | failures | meaning |
|---|---|---|
| intent | 5 | wrong label, or refused / 'rephrase' when it should answer |
| entity | 3 | wrong or missing ids / years, or answered where it should ask (or the reverse) |
| query | 3 | wrong template, wrong rows, or a database error |
| rows_misread | 0 | answer leaves out the headline value the rows contain (needs --llm) |
| hallucination | 0 | a number in the answer is not in the rows or question, or no-data message missing (needs --llm) |
| pipeline_error | 0 | the pipeline raised an exception (a bug) |
| invalid_item | 0 | the test item disagrees with the graph: fix the item |

Failures by category: follow_up 3, standard 8

## intent (5)

Example:

- **QA-016** (standard): 'Who retired from the 2021 British Grand Prix and why?'
  - expected: behavior=answer, intent=race_result, gold template=race_result.retirements
  - got: label=constructor_stats, intent=constructor_stats, behavior=clarify, template=None
  - why it failed: label=constructor_stats intent=constructor_stats (expected label=None intent=race_result); rules: highest pattern score

Others: QA-019, QA-029, QA-032, QA-051

## entity (3)

Example:

- **QA-014** (standard): 'Who won at Silverstone in 2020?'
  - expected: behavior=answer, intent=race_result, gold template=race_result.winner_by_circuit_year
  - got: label=race_result, intent=race_result, behavior=clarify, template=None
  - why it failed: asked instead of answering: Which race do you mean? Please give the Grand Prix and the year (e.g. the 2021 Italian Grand Prix).
  - probe note: two races at Silverstone in 2020, so the race cannot be resolved to one raceId; the circuit+year template must run

Others: QA-020, QA-028

## query (3)

Example:

- **QA-011** (standard): 'Who outqualified the other more often, Lando Norris or Daniel Ricciardo?'
  - expected: behavior=answer, intent=head_to_head, gold template=head_to_head.qualifying_battle
  - got: label=head_to_head, intent=head_to_head, behavior=answer, template=head_to_head.finish_ahead
  - why it failed: template head_to_head.finish_ahead ran, expected head_to_head.qualifying_battle
  - probe note: choose_template looks for the stem 'qualif' at a word start, so 'outqualified' may fall through to finish_ahead

Others: QA-052, QA-053

## rows_misread (0)

No failures at this stage. (Run with `--llm` to enable it.)

## hallucination (0)

No failures at this stage. (Run with `--llm` to enable it.)

## pipeline_error (0)

No failures at this stage.

## invalid_item (0)

No failures at this stage.
