# Rating rubric for `quality_sheet.csv`

Two team members rate every row on their own, without looking at each other's scores.
Rater 1 fills only `rater_1_fluency_1_5` and `rater_1_causal_language`; rater 2 fills only the `rater_2_` columns.
Rate how the answer reads. Whether its numbers are right is checked automatically elsewhere.

## Fluency (1 to 5)

| Score | Meaning |
| --- | --- |
| 5 | Reads like a knowledgeable fan wrote it: clear, natural, well organised, nothing wasted |
| 4 | Clear and correct English, small awkwardness (a stiff phrase, a little repetition, odd formatting) |
| 3 | Understandable, but clumsy: heavy repetition, robotic wording, or a list where a sentence would do |
| 2 | Hard to follow: confusing order, broken sentences, internal names or raw field names shown to the user |
| 1 | Unreadable or broken: loops, repeated blocks, garbled names, cut off mid-sentence |

## Causal language (yes / no)

`yes` when the answer claims one thing caused or explains another, for example "won because he started on
pole", "the reliability led to more points", "this drove the result". Plain facts ("started on pole and won")
are `no`. Write exactly `yes` or `no`.

## Check and summarise

    python eval/summarize_ratings.py --check     # lists cells still empty or invalid
    python eval/summarize_ratings.py             # per-model table + agreement -> quality_summary.md
