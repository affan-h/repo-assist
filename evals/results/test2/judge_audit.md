Judge `claude-cli:claude-opus-5-6` vs second judge `claude-cli:claude-haiku-5-5` on 246 key-fact decisions from 117 answers: agreement 98%, Cohen's kappa 0.92. 'Covered' rate: judge 87%, second judge 85%.

Correctness under each judge (same answers): agent 76% (judge) vs 76% (second judge); baseline 68% (judge) vs 68% (second judge); closed_book 57% (judge) vs 53% (second judge); strong_rag 89% (judge) vs 89% (second judge).

| Question | System | Key fact | Judge | Second judge |
|---|---|---|---|---|
| RO10 | closed_book | The block's result goes to block_result and if_match then throws :halt with response.finish | yes | no |
| CL1 | closed_book | Parsing would be ambiguous: when --host appears before the option that selects the group, it can't tell which one is meant | yes | no |
| CL13 | agent | The system says it found no such mode or saved history | yes | no |
| AP4 | closed_book | There was no way to represent 'not presented': reading an absent option without a default threw a logic_error | yes | no |
| RO5 | closed_book | It changes the behaviour of the h method | yes | no |
