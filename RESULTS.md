# Preliminary results: retrieval and answer quality

## Retrieval on 200 held-out queries

The corpus contained 3,582 chunks. The comparison is between FTS5 BM25 and
hybrid retrieval using a fine-tuned Qwen3-Embedding-0.6B model. These figures
are from the experiment notes. The embedding model was fine-tuned on an
Ascend 910C.

| Metric | FTS5 BM25 | Hybrid retrieval |
| --- | ---: | ---: |
| Recall@1 | 0.6400 | 0.8450 |
| Recall@5 | 0.8100 | 0.9400 |
| MRR@5 | 0.7149 | 0.8847 |

## Answer evaluation on 30 held-out questions

A separate evaluation on a T4-backed environment compared answers with and
without retrieved context. The metric is mean token-overlap F1 against
reference answers, not executable correctness. These aggregates were checked
against the stored evaluation summaries.

| Configuration | No retrieval | With retrieval |
| --- | ---: | ---: |
| Qwen3-4B, FTS5 retrieval | 0.1700 | 0.3144 |
| Qwen3-4B + RAFT LoRA, FTS5 retrieval | 0.2422 | 0.3095 |
| Qwen3-4B + RAFT LoRA, hybrid retrieval | 0.2422 | 0.3803 |

In the hybrid run, answers with context outscored the no-retrieval answers on
27 of 30 questions. LoRA with FTS5 alone did **not** improve on the earlier
FTS5-with-context score (0.3095 vs 0.3144). In the hybrid run, 3 of 4 extracted
Python code blocks from answers with context passed a syntax check; this is
not a runtime or hardware validation.

## Scope

These are small, preliminary measurements from two different evaluations.
The answer evaluation is not an Ascend throughput benchmark and does not
validate the 12 migration exercises in this repository. Only aggregate
results are included. The evaluation set, raw outputs and experiment software
needed to reproduce the measurements are not part of this release.
