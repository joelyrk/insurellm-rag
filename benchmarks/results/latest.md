# InsureLLM baseline vs. advanced benchmark

Generated: 2026-07-31T18:37:33.943360+00:00

| Metric | Baseline | Advanced | Advanced - baseline |
|---|---:|---:|---:|
| Retrieval MRR | 0.705 | 0.863 | +0.158 |
| Retrieval nDCG | 0.701 | 0.840 | +0.139 |
| Retrieval keyword coverage (%) | 81.9 | 91.9 | +10.0 |
| Retrieval error rate (%) | 0.0 | 0.0 | +0.0 |
| Retrieval p50 latency (ms) | 407 | 2657 | +2251 |
| Retrieval p95 latency (ms) | 605 | 3396 | +2791 |
| Citation validity (%) | 100.0 | 100.0 | +0.0 |
| Answer keyword coverage (%) | 82.1 | 85.7 | +3.6 |
| Judge accuracy (1-5) | 3.71 | 3.86 | +0.14 |
| Judge completeness (1-5) | 3.64 | 3.71 | +0.07 |
| Judge relevance (1-5) | 4.71 | 3.93 | -0.79 |
| Answer error rate (%) | 0.0 | 0.0 | +0.0 |
| Answer p50 latency (ms) | 1964 | 4028 | +2064 |
| Answer p95 latency (ms) | 2772 | 5926 | +3154 |

## Methodology

- Retrieval cases: 35
- Answer cases: 14
- Selection: first N cases per category in dataset order (deterministic)
- LLM judge enabled: True
- Retrieval relevance: case-insensitive expected-keyword occurrence proxy
- Latency scope: wall-clock milliseconds; answer latency excludes judge latency
- Quality averages include successful cases only; error rates are reported separately.

> Keyword relevance is a reproducible proxy, not human document-level relevance judgment.
> Generation and LLM-judge scores can vary between runs; this report is one run, not a statistical confidence interval.
