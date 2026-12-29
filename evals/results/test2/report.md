**test2 split**: 39 of 39 questions answered by every system, 1 run(s) each. Agent model `claude-cli:claude-sonnet-5-6`, judge `claude-cli:claude-opus-5-6`. Brackets: 95% bootstrap interval over questions.

| Metric | agent | strong_rag | baseline | closed_book |
|---|---|---|---|---|
| Correctness | 76% [62%–88%] | 89% [80%–97%] | 68% [54%–82%] | 57% [44%–71%] |
| Correctness, answerable questions | 89% [77%–99%] | 96% [91%–100%] | 62% [45%–79%] | 51% [36%–67%] |
| Correct declines (unanswerable) | 33% | 67% | 89% | 78% |
| False declines (answerable) | 3% | 0% | 27% | 20% |
| Gold evidence cited | 97% | 100% | 63% | 0% |
| Why: rationale quoted from a gold source | 93% | 93% | 92% | – |
| Claims supported by cited evidence | 93% | 92% | 90% | – |
| Latency p50 | 19.4s | 13.9s | 6.7s | 6.7s |
| Latency p95 | 37.5s | 35.0s | 11.8s | 9.1s |
| Answers with a valid latency | 39 | 39 | 39 | 39 |
| LLM calls per question | 3.9 | 2.3 | 1.1 | 1.0 |
| Tokens per question | 34,603 | 33,231 | 6,658 | 2,351 |
| Runs with errors | 1 | 0 | 0 | 0 |

| Agent vs | Difference | 95% interval | Interval by source | Sign-flip p | Solved only by agent / other | McNemar p |
|---|---|---|---|---|---|---|
| strong_rag | -13% | -25% to -3% | -26% to -3% (33 sources) | 0.032 | 0 / 6 | 0.031 |
| baseline | +8% | -10% to +25% | -14% to +24% (33 sources) | 0.453 | 8 / 6 | 0.791 |
| closed_book | +19% | -2% to +39% | -5% to +39% (33 sources) | 0.088 | 11 / 6 | 0.332 |

| Repository | n | agent | strong_rag | baseline | closed_book |
|---|---|---|---|---|---|
| argparse | 13 | 85% | 92% | 74% | 54% |
| clikt | 13 | 69% | 92% | 65% | 45% |
| roda | 13 | 74% | 83% | 65% | 73% |

| Category | n | agent | strong_rag | baseline | closed_book |
|---|---|---|---|---|---|
| why | 15 | 93% | 100% | 80% | 39% |
| where | 2 | 100% | 100% | 50% | 25% |
| unanswerable | 9 | 33% | 67% | 89% | 78% |
| how | 6 | 94% | 94% | 28% | 58% |
| what | 6 | 83% | 92% | 67% | 75% |
| topology | 1 | 0% | 67% | 0% | 100% |
