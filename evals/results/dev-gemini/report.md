**dev split**: 56 of 56 questions answered by every system, 1 run(s) each. Agent model `google:gemini-3.5-flash-lite`, judge `google:gemini-3.5-flash-lite`. Brackets: 95% bootstrap interval over questions.

> 56 of these questions and reference answers were drafted by an AI assistant and have **not been reviewed by a person**.

| Metric | agent | strong_rag | baseline | closed_book |
|---|---|---|---|---|
| Correctness | 79% [69%–88%] | 65% [53%–76%] | 48% [36%–60%] | 23% [12%–33%] |
| Correctness, answerable questions | 75% [65%–86%] | 61% [49%–73%] | 39% [26%–51%] | 10% [3%–18%] |
| Correct declines (unanswerable) | 100% | 88% | 100% | 100% |
| False declines (answerable) | 15% | 27% | 46% | 75% |
| Gold evidence cited | 81% | 77% | 52% | 0% |
| Why: rationale quoted from a gold source | 62% | 83% | 86% | – |
| Claims supported by cited evidence | 99% | 98% | 92% | – |
| Latency p50 | 10.6s | 5.4s | 1.8s | 1.4s |
| Latency p95 | 21.0s | 8.7s | 3.6s | 2.5s |
| Answers with a valid latency | 47 | 52 | 55 | 56 |
| LLM calls per question | 7.4 | 2.2 | 1.1 | 1.0 |
| Tokens per question | 48,376 | 22,585 | 3,985 | 518 |
| Runs with errors | 7 | 0 | 0 | 0 |

| Agent vs | Difference | 95% interval | Interval by source | Sign-flip p | Solved only by agent / other | McNemar p |
|---|---|---|---|---|---|---|
| strong_rag | +14% | +4% to +25% | +5% to +26% (35 sources) | 0.012 | 11 / 2 | 0.022 |
| baseline | +31% | +20% to +43% | +19% to +46% (35 sources) | 0.000 | 19 / 0 | 0.000 |
| closed_book | +56% | +44% to +68% | +43% to +67% (35 sources) | 0.000 | 34 / 0 | 0.000 |

| Repository | n | agent | strong_rag | baseline | closed_book |
|---|---|---|---|---|---|
| httpx | 30 | 75% | 67% | 49% | 18% |
| got | 26 | 84% | 62% | 46% | 28% |

| Category | n | agent | strong_rag | baseline | closed_book |
|---|---|---|---|---|---|
| how | 10 | 61% | 58% | 23% | 17% |
| topology | 6 | 91% | 46% | 17% | 0% |
| unanswerable | 7 | 100% | 86% | 100% | 100% |
| why | 14 | 52% | 36% | 43% | 7% |
| what | 10 | 100% | 97% | 73% | 27% |
| where | 9 | 93% | 78% | 33% | 4% |
