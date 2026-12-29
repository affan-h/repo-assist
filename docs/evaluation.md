# Evaluation

**39 held-out questions** on argparse (C++), Roda (Ruby) and Clikt (Kotlin), run once on 29 December 2026 with the system
frozen beforehand. Nine can't be answered from the repository, to test whether a system admits it.

Every system uses the same index, answer format, citation checks and model (Claude Sonnet 5.6), except that the last one
gets no evidence. Claude Opus 5.6 graded which key facts each answer states.

| Metric | RAG-Fusion | Agent | Standard RAG | No retrieval |
|---|---|---|---|---|
| **Correctness, all 39** | **89%** [80–97] | 76% [62–88] | 68% [54–82] | 57% [44–71] |
| Correctness, 30 answerable | **96%** [91–100] | 89% [77–99] | 62% [45–79] | 51% [36–67] |
| Declined, 9 unanswerable | 67% | 33% | **89%** | 78% |
| Cited the expected source | 100% | 97% | 63% | 0% |
| Claims supported by the cited source | 92% | 93% | 90% | – |
| Model calls / tokens per question | 2.3 / 33k | 3.9 / 35k | 1.1 / 7k | 1.0 / 2k |

Brackets are 95% intervals. In the code and result files, RAG-Fusion is `strong_rag`, standard RAG is `baseline` and no
retrieval is `closed_book`. [Full report](../evals/results/test2/report.md)

## What it shows

- **RAG-Fusion beat the agent** by 13 points [3–25], p = 0.03. On answerable questions alone the 7-point gap could be chance.
- **The agent beat standard RAG by 27 points** [11–43] on answerable questions. Over all 39 the gap is 8 points, which could
  be chance.
- **The agent's main weakness was declining.** On 6 of 9 unanswerable questions it said the feature doesn't exist but didn't
  mark the answer as declined, which counts as wrong. Counting those as right, a rule chosen after seeing the results,
  gives RAG-Fusion 97% and the agent 92%.

## Known problems

- **Only Claude models have graded the answers.** A second one, Haiku 5.5, agreed on 98% of 246 decisions (kappa 0.92), but
  that isn't independent. No person has graded them.
- **An AI assistant drafted the questions and reference answers.** The author approved them before the run.
- **One reference answer is wrong** (CL8). The agent was right and lost the point. The score was left as it was.
- **It is small, and was run once.** Read the intervals, not just the averages.
- **The model already knows these projects.** It got 51% of answerable questions with no evidence at all.
- **These questions are now used up.** Any change based on these results needs new ones for a fair test.

## Search on its own

How often the right source is in the top 5 results, with no language model involved. These 86 questions were used during
development.

| Questions | Keyword | Vector | Combined |
|---|---|---|---|
| Code and docs (55) | 80% | 65% | **84%** |
| History (31) | 68% | 58% | **71%** |
| **All 86** | 76% | 63% | **79%** |

Combining them helps a little: 3 more questions out of 86.

## Reproduce it

```bash
repo-assist ingest p-ranav/argparse  --ref 7d093f8e1201db2dded2eee94de77665698ee9dc
repo-assist ingest jeremyevans/roda  --ref b102e9ac646a49c47eb99c8774ad3c261d1589ec
repo-assist ingest ajalt/clikt       --ref 2abee8970c351100a07a7ea5f627fda56088b115
python evals/run_eval.py --split test2      # about 440 model calls; resumes if interrupted
python evals/judge_audit.py --split test2   # the second grader
pytest
```

Pinned commits for the development questions are in `evals/questions.json`.
