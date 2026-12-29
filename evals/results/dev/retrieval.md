Vector backend: exact

| Subset | Retriever | n | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|---|---|
| all | bm25 | 51 | 0.31 | 0.69 | 0.78 | 0.46 |
| all | dense | 51 | 0.37 | 0.61 | 0.73 | 0.48 |
| all | hybrid | 51 | 0.35 | 0.76 | 0.86 | 0.52 |
| code_and_docs | bm25 | 38 | 0.32 | 0.76 | 0.82 | 0.48 |
| code_and_docs | dense | 38 | 0.39 | 0.61 | 0.71 | 0.49 |
| code_and_docs | hybrid | 38 | 0.32 | 0.79 | 0.87 | 0.51 |
| history | bm25 | 13 | 0.31 | 0.46 | 0.69 | 0.41 |
| history | dense | 13 | 0.31 | 0.62 | 0.77 | 0.44 |
| history | hybrid | 13 | 0.46 | 0.69 | 0.85 | 0.55 |
