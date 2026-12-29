**dev split**: 12 of 56 questions answered by every system, 1 run(s) each. Agent model `claude-cli:claude-sonnet-5-6`, judge `claude-cli:claude-opus-5-6`. Brackets: 95% bootstrap interval over questions.

> 56 of these questions and reference answers were drafted by an AI assistant and have **not been reviewed by a person**.

| Metric | agent | strong_rag | baseline | closed_book |
|---|---|---|---|---|
| Correctness | 92% [78%–100%] | 92% [80%–100%] | 63% [38%–86%] | 61% [33%–86%] |
| Correctness, answerable questions | 90% [77%–100%] | 91% [78%–100%] | 55% [28%–80%] | 73% [43%–100%] |
| Correct declines (unanswerable) | 100% | 100% | 100% | 0% |
| False declines (answerable) | 0% | 0% | 30% | 10% |
| Gold evidence cited | 90% | 100% | 80% | 0% |
| Why: rationale quoted from a gold source | 50% | 100% | 100% | – |
| Claims supported by cited evidence | 85% | 95% | 93% | – |
| Latency p50 | 23.3s | 17.1s | 7.1s | 6.8s |
| Latency p95 | 32.4s | 26.7s | 16.2s | 9.9s |
| Answers with a valid latency | 12 | 12 | 12 | 12 |
| LLM calls per question | 4.1 | 2.2 | 1.2 | 1.0 |
| Tokens per question | 38,298 | 31,513 | 7,387 | 2,885 |
| Runs with errors | 0 | 0 | 0 | 0 |

| Agent vs | Difference | 95% interval | Interval by source | Sign-flip p | Solved only by agent / other | McNemar p |
|---|---|---|---|---|---|---|
| strong_rag | -1% | -17% to +15% | -17% to +15% (9 sources) | 1.000 | 1 / 1 | 1.000 |
| baseline | +29% | -2% to +59% | -0% to +56% (9 sources) | 0.125 | 4 / 1 | 0.375 |
| closed_book | +31% | +3% to +58% | +4% to +70% (9 sources) | 0.127 | 4 / 0 | 0.125 |

| Repository | n | agent | strong_rag | baseline | closed_book |
|---|---|---|---|---|---|
| httpx | 6 | 83% | 94% | 67% | 72% |
| got | 6 | 100% | 90% | 59% | 50% |

| Category | n | agent | strong_rag | baseline | closed_book |
|---|---|---|---|---|---|
| how | 2 | 100% | 100% | 10% | 100% |
| topology | 2 | 100% | 70% | 0% | 50% |
| what | 2 | 83% | 83% | 83% | 100% |
| where | 2 | 100% | 100% | 83% | 100% |
| why | 2 | 67% | 100% | 100% | 17% |
| unanswerable | 2 | 100% | 100% | 100% | 0% |
