# InsureLLM baseline vs. advanced benchmark

Generated: 2026-07-31T17:56:13.124833+00:00

| Metric | Baseline | Advanced | Advanced - baseline |
|---|---:|---:|---:|
| Retrieval MRR | 0.705 | 0.852 | +0.148 |
| Retrieval nDCG | 0.701 | 0.828 | +0.128 |
| Retrieval keyword coverage (%) | 81.9 | 90.5 | +8.6 |
| Retrieval error rate (%) | 0.0 | 0.0 | +0.0 |
| Retrieval p50 latency (ms) | 323 | 2733 | +2410 |
| Retrieval p95 latency (ms) | 549 | 4621 | +4072 |
| Citation validity (%) | 100.0 | 100.0 | +0.0 |
| Answer keyword coverage (%) | 80.4 | 80.4 | +0.0 |
| Judge accuracy (1-5) | 3.29 | 3.57 | +0.29 |
| Judge completeness (1-5) | 3.64 | 3.79 | +0.14 |
| Judge relevance (1-5) | 4.71 | 4.64 | -0.07 |
| Answer error rate (%) | 0.0 | 0.0 | +0.0 |
| Answer p50 latency (ms) | 1420 | 3586 | +2167 |
| Answer p95 latency (ms) | 2920 | 4377 | +1457 |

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
