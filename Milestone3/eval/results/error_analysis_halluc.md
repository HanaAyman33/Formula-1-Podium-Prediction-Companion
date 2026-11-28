# Task F: error analysis

Run at 2026-11-28 20:15:47 · follow-up message mode: current

**0/4 QA items passed, 4 failed.**

| stage | failures | meaning |
|---|---|---|
| intent | 0 | wrong label, or refused / 'rephrase' when it should answer |
| entity | 0 | wrong or missing ids / years, or answered where it should ask (or the reverse) |
| query | 0 | wrong template, wrong rows, or a database error |
| rows_misread | 0 | answer leaves out the headline value the rows contain (needs --llm) |
| hallucination | 4 | a number in the answer is not in the rows or question, or no-data message missing (needs --llm) |
| pipeline_error | 0 | the pipeline raised an exception (a bug) |
| invalid_item | 0 | the test item disagrees with the graph: fix the item |

Failures by category: empty_result 1, standard 3

## intent (0)

No failures at this stage.

## entity (0)

No failures at this stage.

## query (0)

No failures at this stage.

## rows_misread (0)

No failures at this stage. (Run with `--llm` to enable it.)

## hallucination (4)

Example:

- **QA-001** (standard): 'How many points did Max Verstappen score in 2023?'
  - expected: behavior=answer, intent=driver_stats, gold template=driver_stats.season_points
  - got: label=driver_stats, intent=driver_stats, behavior=answer, template=driver_stats.season_points
  - why it failed: numbers ['987'] are in neither the rows nor the question

Others: QA-005, QA-013, QA-033

## pipeline_error (0)

No failures at this stage.

## invalid_item (0)

No failures at this stage.
