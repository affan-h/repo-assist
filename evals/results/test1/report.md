**test1 split**: 37 of 37 questions answered by every system, 1 run(s) each. Agent model `google:gemini-3.5-flash-lite`, judge `google:gemini-3.5-flash-lite`. Brackets: 95% bootstrap interval over questions.

> 37 of these questions and reference answers were drafted by an AI assistant and have **not been reviewed by a person**.

| Metric | agent | baseline |
|---|---|---|
| Correctness | 75% [62%–88%] | 56% [41%–72%] |
| Correctness, answerable questions | 74% [59%–87%] | 54% [38%–70%] |
| Correct declines (unanswerable) | 100% | 100% |
| False declines (answerable) | 17% | 43% |
| Gold evidence cited | 57% | 57% |
| Why: rationale quoted from a gold source | 48% | 87% |
| Claims supported by cited evidence | 98% | 95% |
| Latency p50 | 7.6s | 2.0s |
| Latency p95 | 19.7s | 5.8s |
| Answers with a valid latency | 37 | 37 |
| LLM calls per question | 5.5 | 1.1 |
| Tokens per question | 26,379 | 3,778 |
| Runs with errors | 1 | 0 |

| Agent vs | Difference | 95% interval | Interval by source | Sign-flip p | Solved only by agent / other | McNemar p |
|---|---|---|---|---|---|---|
| baseline | +19% | +3% to +35% | -1% to +38% (26 sources) | 0.040 | 9 / 2 | 0.065 |

**Under the original labels** (cY7 relabelled after the run): agent 73%, baseline 59%.

| Agent vs | Difference | 95% interval | Interval by source | Sign-flip p | Solved only by agent / other | McNemar p |
|---|---|---|---|---|---|---|
| baseline | +14% | -4% to +30% | -9% to +33% (26 sources) | 0.165 | 8 / 3 | 0.227 |

| Repository | n | agent | baseline |
|---|---|---|---|
| chi | 17 | 86% | 53% |
| got | 12 | 64% | 47% |
| httpx | 8 | 69% | 77% |

| Category | n | agent | baseline |
|---|---|---|---|
| what | 3 | 89% | 67% |
| how | 5 | 80% | 40% |
| where | 1 | 100% | 100% |
| topology | 1 | 100% | 0% |
| why | 25 | 69% | 55% |
| unanswerable | 2 | 100% | 100% |
