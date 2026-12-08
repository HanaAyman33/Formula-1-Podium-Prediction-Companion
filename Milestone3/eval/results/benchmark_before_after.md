# LLM benchmark: before and after

Same 10 QA cases, same retrieved rows, 3 models x zero-shot / few-shot. Both runs re-scored with the same checker.

## Before

| model / style | correct | unsupported | missing | scope stated | internal leak | fallback | latency s | input tok | output tok |
|---|---|---|---|---|---|---|---|---|---|
| gpt_oss_120b few_shot | 10/10 | 0 | 0 | 10/10 | 2 | 0 | 1.32 | 797 | 100 |
| gpt_oss_120b zero_shot | 10/10 | 0 | 0 | 10/10 | 1 | 0 | 1.50 | 502 | 105 |
| gpt_oss_20b few_shot | 10/10 | 0 | 0 | 10/10 | 0 | 0 | 0.84 | 797 | 106 |
| gpt_oss_20b zero_shot | 10/10 | 0 | 0 | 10/10 | 0 | 0 | 1.10 | 502 | 96 |
| qwen3_8_27b few_shot | 10/10 | 0 | 0 | 0/10 | 0 | 0 | 1.85 | 858 | 53 |
| qwen3_8_27b zero_shot | 10/10 | 0 | 0 | 2/10 | 0 | 0 | 1.54 | 483 | 61 |

## After

| model / style | correct | unsupported | missing | scope stated | internal leak | fallback | latency s | input tok | output tok |
|---|---|---|---|---|---|---|---|---|---|
| gpt_oss_120b few_shot | 10/10 | 0 | 0 | 10/10 | 0 | 0 | 1.82 | 921 | 94 |
| gpt_oss_120b zero_shot | 10/10 | 0 | 0 | 10/10 | 0 | 0 | 0.76 | 573 | 105 |
| gpt_oss_20b few_shot | 10/10 | 0 | 0 | 10/10 | 0 | 0 | 0.65 | 921 | 86 |
| gpt_oss_20b zero_shot | 10/10 | 0 | 0 | 10/10 | 0 | 0 | 0.71 | 573 | 80 |
| qwen3_8_27b few_shot | 10/10 | 0 | 0 | 10/10 | 0 | 0 | 3.15 | 994 | 65 |
| qwen3_8_27b zero_shot | 10/10 | 0 | 0 | 10/10 | 0 | 0 | 0.80 | 554 | 66 |

## Totals

| metric | before | after |
|---|---|---|
| correct answers | 60 | 60 |
| unsupported numbers | 0 | 0 |
| missing headline values | 0 | 0 |
| answers stating their scope | 42 | 60 |
| answers leaking internal names | 3 | 0 |
| fallbacks | 0 | 0 |
