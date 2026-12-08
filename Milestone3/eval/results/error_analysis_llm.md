# Task F: error analysis

Run at 2026-12-08 17:35:07 · follow-up message mode: current

**69/69 QA items passed, 0 failed.**

| stage | failures | meaning |
|---|---|---|
| intent | 0 | wrong label, or refused / 'rephrase' when it should answer |
| entity | 0 | wrong or missing ids / years, or answered where it should ask (or the reverse) |
| query | 0 | wrong template, wrong rows, or a database error |
| rows_misread | 0 | answer leaves out the headline value the rows contain (needs --llm) |
| hallucination | 0 | a number in the answer is not in the rows or question, or no-data message missing (needs --llm) |
| pipeline_error | 0 | the pipeline raised an exception (a bug) |
| invalid_item | 0 | the test item disagrees with the graph: fix the item |

Failures by category: none

## intent (0)

No failures at this stage.

## entity (0)

No failures at this stage.

## query (0)

No failures at this stage.

## rows_misread (0)

No failures at this stage. (Run with `--llm` to enable it.)

## hallucination (0)

No failures at this stage. (Run with `--llm` to enable it.)

## pipeline_error (0)

No failures at this stage.

## invalid_item (0)

No failures at this stage.
