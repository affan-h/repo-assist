Vector backend: exact

| Subset | Retriever | n | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|---|---|
| all | bm25 | 35 | 0.54 | 0.86 | 0.94 | 0.69 |
| all | dense | 35 | 0.40 | 0.66 | 0.77 | 0.52 |
| all | hybrid | 35 | 0.51 | 0.83 | 0.86 | 0.64 |
| code_and_docs | bm25 | 17 | 0.53 | 0.88 | 0.94 | 0.68 |
| code_and_docs | dense | 17 | 0.35 | 0.76 | 0.94 | 0.56 |
| code_and_docs | hybrid | 17 | 0.65 | 0.94 | 1.00 | 0.75 |
| history | bm25 | 18 | 0.56 | 0.83 | 0.94 | 0.69 |
| history | dense | 18 | 0.44 | 0.56 | 0.61 | 0.49 |
| history | hybrid | 18 | 0.39 | 0.72 | 0.72 | 0.54 |
