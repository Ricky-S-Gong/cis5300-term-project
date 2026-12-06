# Gemma routing on GSM8K

All three probes improved over matched random routing at the main dev target of 25%. Test call rates rose to 29.40–31.68% and test accuracy rose from 61.18% with 1B-only to 75.18–75.77%. Raw Last + MLP had the highest point estimate and used the most 4B calls of the three. The paired intervals for all raw versus tuned SAE comparisons included zero.

## Full-test accuracy

Each router row averages seeds 5300–5304 on 1,319 paired questions. Both models generated one greedy answer per question. The dev target selects a threshold on 747 questions, and the locked threshold is applied to each test question independently. For each probe, seed and budget, matched random chooses a random subset of questions of the same size as the probe's upgraded subset. It uses the call count and question IDs without consulting answer correctness. Repairs and regressions are mean question counts across those seeds.

| Policy at the 25% dev target | Actual calls | Accuracy | Δ vs 1B (pp) | Repairs | Regressions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1B-only | 0.00% | 61.18% | 0.00 | 0 | 0 |
| Raw Mean32 + MLP | 30.40% | 75.18% | +14.00 | 191.8 | 7.2 |
| Random matched to Raw Mean32 + MLP | 30.40% | 69.99% | +8.81 | 124.0 | 7.8 |
| Raw Last + MLP | 31.68% | 75.77% | +14.59 | 202.2 | 9.8 |
| Random matched to Raw Last + MLP | 31.68% | 70.36% | +9.17 | 129.0 | 8.0 |
| Tuned SAE Last + logistic | 29.40% | 75.39% | +14.21 | 195.8 | 8.4 |
| Random matched to Tuned SAE Last + logistic | 29.40% | 69.61% | +8.43 | 118.8 | 7.6 |

| Policy | 10% dev target call rate / accuracy | 50% dev target call rate / accuracy |
| --- | ---: | ---: |
| Raw Mean32 + MLP | 12.07% / 67.63% | 53.95% / 82.97% |
| Random matched to Raw Mean32 + MLP | 12.07% / 64.75% | 53.95% / 76.35% |
| Raw Last + MLP | 12.46% / 67.16% | 55.12% / 83.38% |
| Random matched to Raw Last + MLP | 12.46% / 64.87% | 55.12% / 76.63% |
| Tuned SAE Last + logistic | 13.51% / 67.75% | 55.62% / 83.18% |
| Random matched to Tuned SAE Last + logistic | 13.51% / 65.29% | 55.62% / 76.86% |

1B-only had 7.96% parsing failures and 7.96% truncation. At the 25% dev target, parsing failure and truncation were 4.05% / 3.97% for Raw Mean32, 3.75% / 3.67% for Raw Last, and 4.17% / 4.09% for tuned SAE. Parsing failures counted as wrong. Rates for the matched random policies are in the accuracy CSV.

## Paired comparisons

The percentile bootstrap used 10,000 resamples of questions, preserving each question's paired model answers and all five probe seed decisions. The 95% intervals use per-comparison α = 0.05.

| Primary contrast at the 25% dev target | Difference (pp) | 95% CI (pp) |
| --- | ---: | ---: |
| Raw Mean32 + MLP minus matched random | +5.19 | [3.61, 6.84] |
| Raw Last + MLP minus matched random | +5.41 | [3.79, 7.08] |
| Tuned SAE Last + logistic minus matched random | +5.78 | [4.20, 7.35] |
| Raw Last + MLP minus Raw Mean32 + MLP | +0.59 | [−0.52, 1.68] |
| Raw Last + MLP minus Tuned SAE Last + logistic | +0.38 | [−0.42, 1.23] |
| Tuned SAE Last + logistic minus Raw Mean32 + MLP | +0.21 | [−1.09, 1.46] |

In a post hoc **offline** sensitivity check, ranking the whole test set and escalating exactly 330 questions per seed (25.02%) gave 73.16% for Raw Mean32, 72.84% for Raw Last, and 73.62% for tuned SAE. Tuned SAE minus Raw Last was +0.77 pp (95% CI [−0.03, 1.61]). All three pairwise intervals included zero. This analysis uses test-set-wide ranking and is separate from the locked per-request policies.

## Online latency and memory

The timing sample used 48 common test questions, batch one, seed 5300 and three warmups per policy. Strategies ran serially on one NVIDIA A100 80GB PCIe. Both Gemma models used FP32 eager attention. The 1B-only baseline kept one model resident and routers kept both models and one probe resident. The matched random results come from offline replay and have no online timing measurements. Each request synchronized CUDA. The memory mean is the mean of per-request PyTorch allocated peaks. The peak column is the largest such peak.

| Policy | Mean (s) | p50 (s) | p95 (s) | Mean peak / peak (GiB) | Timed 4B calls | Timed accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1B-only | 15.96 | 7.10 | 54.70 | 3.78 / 3.80 | 0.00% | 58.33% |
| Raw Mean32 + MLP | 12.35 | 7.84 | 48.32 | 19.83 / 20.01 | 27.08% | 75.00% |
| Raw Last + MLP | 10.19 | 7.38 | 25.49 | 19.83 / 20.01 | 31.25% | 85.42% |
| Tuned SAE Last + logistic | 13.59 | 8.30 | 54.53 | 19.90 / 20.08 | 29.17% | 79.17% |

The routers' mean 1B prefill took 30–31 ms and the probe took 0.61–0.63 ms. Upgrades include the already-paid 1B prefill. Generation and remaining overhead accounted for nearly all request latency. In this sample, 1B-only generated 594 tokens per answer on average and hit the cap six times. All 192 reported timed answers matched their cached output tokens, and all 144 timed router decisions matched the offline replay.

## Reproducibility and presentation

- All 747 dev outputs, parsed answers and correctness labels matched M2. Full-dev corrected probe probabilities differed from M3 by at most 0.000108. Sixteen singleton dev questions matched all 720 checked routing decisions based on M3 reference scores and batch scores.
- The Spruce process wrote the threshold lock before test generation. The original GSM8K test questions were previously used in M2 and M3. The offline generation cache used a separately validated batch size of 24 for test, with the same greedy settings and cap. Online measurement used batch one.
- **Slide takeaway.** At an actual 29–32% upgrade rate, probing recovered about 14 pp over 1B-only and 5–6 pp over matched random. Raw and tuned SAE differences were inconclusive. Raw Last had the lowest mean and p95 latency among the three routers on the 48-question online sample.
- The display tables and dev lock are in `examples/`. The team archive contains the original replay tables, per-question outputs and decisions, full timing traces, and replay verification. [Team Drive Milestone 4 folder](https://drive.google.com/drive/folders/1LcBFdKxHGztKBHQvImow01-Nbs-1w0v9)
