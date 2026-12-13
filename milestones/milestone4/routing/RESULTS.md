# GSM8K routing results in the final report

The development targets freeze per-probe, per-seed thresholds. The table
averages seeds 5300–5304 on 1,319 questions. Random routing matches the actual
4B call count for each probe and seed. Changes are in percentage points.

| Policy at the 25% dev target | 4B calls (%) | Accuracy (%) | vs. 1B | vs. matched random |
| --- | ---: | ---: | ---: | ---: |
| 1B only | 0.00 | 61.18 | — | — |
| Raw Mean32 MLP | 30.40 | 75.18 | +14.00 | +5.19 |
| Raw Last MLP | 31.68 | 75.77 | +14.59 | +5.41 |
| Tuned SAE Last logistic | 29.40 | 75.39 | +14.21 | +5.78 |

| Router | 10% target: call rate / accuracy (%) | 25% target | 50% target |
| --- | ---: | ---: | ---: |
| Raw Mean32 MLP | 12.07 / 67.63 | 30.40 / 75.18 | 53.95 / 82.97 |
| Raw Last MLP | 12.46 / 67.16 | 31.68 / 75.77 | 55.12 / 83.38 |
| Tuned SAE Last logistic | 13.51 / 67.75 | 29.40 / 75.39 | 55.62 / 83.18 |

The raw last-token MLP corrected 202.2 answers and changed 9.8 correct
answers to wrong on average at the 25% target. Online latency was measured on
48 common requests at batch size one on an A100. The table reports elapsed time
in seconds and peak allocated memory in GiB.

| Policy | Mean | p50 | p95 | Peak GiB |
| --- | ---: | ---: | ---: | ---: |
| 1B only | 15.96 | 7.10 | 54.70 | 3.80 |
| Raw Mean32 MLP | 12.35 | 7.84 | 48.32 | 20.01 |
| Raw Last MLP | 10.19 | 7.38 | 25.49 | 20.01 |
| Tuned SAE Last logistic | 13.59 | 8.30 | 54.53 | 20.08 |

See the [output guide](../../../submission/output/README.md) for test replay
commands.
