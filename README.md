# Before the Answer: What Prompt Activations Reveal About Math Reasoning Failures

Ricky Gong · Eric Gu · Allan Meng · Jerry Li

University of Pennsylvania · CIS 5300, Natural Language Processing · Fall 2026

[**Research report (PDF)**](https://drive.google.com/file/d/1POuHyX0O67JKpOokRXyNmj8jdwJ4W3y5/view) · [**Presentation slides**](https://drive.google.com/file/d/1jCg4f8OVemn82ZD3t04rOnkbA8JBPV7-/view) · [**Video and project materials**](https://drive.google.com/drive/folders/11LK-dNbSd-UErIWMU8HXHO2jRGrvTGkS)

Can a language model's internal activations reveal whether it will solve a math word problem correctly before it begins generating an answer? We study this question with Gemma 3, using prompt activations to predict reasoning failures, route questions between models, and investigate sparse features associated with recurring mistakes.

<p align="center">
  <img src="assets/teaser.png" width="580" alt="A failure probe uses the Gemma 3 1B prompt state to decide whether a question should be routed to 4B." />
</p>

<p align="center"><em>Selective routing on a GSM8K example. The raw probe escalates the question before generation, and the 4B model recovers the correct answer.</em></p>

## Approach

- **Failure prediction:** Compare raw residual activations with frozen and task-tuned sparse autoencoder (SAE) features from layer 13 of Gemma 3 1B IT. We evaluate logistic, MLP, and LSTM probes across three token-window configurations.
- **Selective routing:** Use predicted failure probabilities to decide which questions to send to Gemma 3 4B IT. Development-set thresholds define three target call rates, with matched random routing as a control.
- **Transfer evaluation:** Apply the GSM8K probes and thresholds unchanged to SVAMP to test cross-dataset routing.
- **Behavior-specific joint ablation:** Identify two recurring reasoning errors, rank SAE latents using training-set annotations, and jointly zero the top 10, 20, or 30 latents at the final prompt token. Compare each intervention with full SAE reconstruction.

## Key findings

### Failure prediction

Across 15 configurations on GSM8K, raw activations achieved the highest test AUROC in every matched comparison. Task tuning improved AUROC over frozen SAE features in four of five settings, and the tuned SAE achieved the highest thresholded classification accuracy.

| Best probe by metric | Test score |
| --- | ---: |
| Raw Last MLP — AUROC | **0.7788** |
| Raw Mean32 MLP — Average precision | **0.6832** |
| Raw Mean32 logistic — Brier score ↓ | **0.1858** |
| Tuned SAE Last logistic — Accuracy | **71.98%** |

### Selective routing and transfer

At the primary 25% development target, all three routers improved GSM8K answer accuracy over 1B-only and matched random routing. The following results average five probe seeds.

| Routing policy | Actual 4B calls | Accuracy | Gain vs. 1B | Gain vs. random |
| --- | ---: | ---: | ---: | ---: |
| Gemma 3 1B only | 0.00% | 61.18% | — | — |
| Raw Mean32 MLP | 30.40% | 75.18% | +14.00 pp | +5.19 pp |
| Raw Last MLP | 31.68% | **75.77%** | +14.59 pp | +5.41 pp |
| Tuned SAE Last logistic | 29.40% | 75.39% | +14.21 pp | **+5.78 pp** |

On 48 batch-one GSM8K requests timed on an NVIDIA A100, Raw Last MLP routing reduced mean latency from 15.96 to 10.19 seconds and p95 latency from 54.70 to 25.49 seconds.

On SVAMP, the unchanged thresholds escalated just 1.74–4.66% of questions. All three routers improved over 1B-only by 0.64–1.24 percentage points. Gains over matched random routing at this target were inconclusive.

### Joint ablation and interpretability

We study *wrong referent* errors (using the wrong quantity or entity in a comparison) and *omitted multiplier* errors (treating a unit count as the total). The table summarizes the strongest observed group sizes on the GSM8K test set.

| Target behavior | Top 20 errors fixed / introduced | Top 20 target-error change | Top 30 answer-accuracy gain |
| --- | ---: | ---: | ---: |
| Wrong referent | 13 / 9 | −0.49 pp | +1.36 pp |
| Omitted multiplier | 11 / 5 | −0.87 pp | +0.91 pp |

Top 20 produced the largest observed net reductions in the two target errors, and Top 30 yielded the largest final-answer accuracy gains. Paired examples illustrate changes to specific reasoning steps. Aggregate target-error changes were statistically inconclusive.

## Reproduce the results

Download the [code, data, and saved predictions archive](https://drive.google.com/file/d/1JVToEPkN49WkPFh8a1hZqtQJ_KVMlBfI/view) and extract it. The archive includes scoring scripts, gold labels, and the experiment outputs used in the report.

- [Setup and evaluation commands](submission/code/README.md)
- [Dataset and split documentation](submission/data/README.md)
- [Saved predictions and expected scores](submission/output/README.md)

The scoring scripts run on CPU using archived outputs. We used Spruce, a remote server with NVIDIA A100 GPUs, for training and inference.

## Code and documentation

| Component | Guide or source |
| --- | --- |
| Dataset preparation and answer parsing | [Data utilities](src/data/) |
| Published baselines and scoring | [Baseline implementation](milestones/milestone2/) |
| Raw, frozen SAE, and task-tuned SAE probes | [Probe experiments](milestones/milestone3/) |
| GSM8K routing and online timing | [Routing](milestones/milestone4/routing/) |
| SVAMP transfer | [Transfer evaluation](milestones/milestone4/routing_transfer/) |
| Feature selection, intervention, and review | [Joint ablation](milestones/milestone4/ablation/) |
| Model revisions and prompt setup | [Experiment settings](docs/experiment.md) |

## Acknowledgments

We thank Yihao Li for her guidance and feedback throughout the project, and Professor Mark Yatskar for teaching the NLP concepts we applied.
