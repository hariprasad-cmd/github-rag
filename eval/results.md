# Retrieval evaluation results

Corpus: pallets/itsdangerous (130 chunks), pallets/markupsafe (99 chunks), pallets/click (1655 chunks) = 1884 chunks.
Benchmark: 32 plain-English questions + 15 exact-identifier questions (each with known correct files), 12 off-topic questions, 6 cross-repo questions. K = 6.

## 1. Retrieval quality by method

| Method | Plain-English R@6 | MRR | Identifier R@6 | MRR | All R@6 | MRR |
|---|---|---|---|---|---|---|
| Keyword only (TF-IDF) | 88% | 0.730 | 100% | 0.833 | 91% | 0.763 |
| Meaning only (MiniLM) | 100% | 0.824 | 100% | 0.811 | 100% | 0.820 |
| Hybrid (weight 0.6) | 97% | 0.809 | 100% | 0.822 | 98% | 0.813 |

## 2. Semantic weight sweep (all on-topic questions)

| Semantic weight | Recall@6 | MRR@10 |
|---|---|---|
| 0.0 | 91% | 0.763 |
| 0.2 | 94% | 0.773 |
| 0.4 | 96% | 0.830 |
| 0.5 | 98% | 0.813 |
| 0.6 | 98% | 0.813 |
| 0.7 | 100% | 0.823 |
| 0.8 | 100% | 0.812 |
| 1.0 | 100% | 0.820 |

## 3. Relevance gating (threshold 0.28)

| Measure | Value |
|---|---|
| Off-topic questions correctly answered NOT_FOUND | 100% |
| On-topic questions wrongly rejected | 0% |
| End-to-end Recall@6 (gating + balancing) | 98% |
| Lowest on-topic best score | 0.303 |
| Highest off-topic best score | 0.251 |
| Median search latency | 13 ms |

## 4. Cross-repo fairness

Minority share = results (out of 6) from the less-represented relevant repo.

| Question | Naive top-K | Round-robin |
|---|---|---|
| How do itsdangerous and click each use exceptions to report errors? | 1/6 | 2/6 |
| Compare how markupsafe escapes text with how itsdangerous encodes signatures. | 0/6 | 3/6 |
| What text formatting helpers do markupsafe and click provide? | 3/6 | 3/6 |
| How do markupsafe and click deal with strings and special characters? | 1/6 | 3/6 |
| How do itsdangerous and markupsafe convert data to safe strings? | 2/6 | 3/6 |
| Which parts of click and itsdangerous deal with time or timestamps? | 1/6 | 0/6 |
| **Average minority share** | **1.3/6** | **2.3/6** |
| All relevant repos present | 83% | 83% |
