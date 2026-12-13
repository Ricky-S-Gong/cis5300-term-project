# Before the Answer: What Prompt Activations Reveal About Math Reasoning Failures

CIS 5300 Natural Language Processing, Fall 2026

Ricky Gong, Eric Gu, Allan Meng, and Jerry Li · University of Pennsylvania

Can a language model's prompt activations tell us it will fail before it starts
answering? We study Gemma 3 on math word problems. We compare raw activations
with frozen and task-tuned sparse autoencoder (SAE) features, route likely
failures from Gemma 3 1B IT to 4B IT, and intervene on groups of SAE latents
associated with two recurring reasoning errors.

- **Probing.** Raw last-token MLP had the highest GSM8K test failure AUROC
  (0.7788). The task-tuned last-token SAE with a logistic probe had the highest
  test classification accuracy (71.98%).
- **Routing.** At the primary 25% development target, Raw Last MLP reached
  75.77% GSM8K accuracy with 31.68% of questions sent to 4B, compared with 61.18%
  for 1B alone. Applying the frozen GSM8K policies to SVAMP improved accuracy
  over 1B alone at lower realized 4B call rates.
- **Joint ablation.** Top 20 gave the largest observed net decrease in wrong
  referents and omitted multipliers. Top 30 gave the largest increase in
  final-answer accuracy for both behaviors. The target-error comparisons were
  statistically inconclusive.

## Final deliverables and reproduction

- [Final report](https://www.overleaf.com/project/6b1837d5836f695aa02041ca)
- [Presentation](https://docs.google.com/presentation/d/1RoyECZYTf2lBt81zUnGoLzAGEqIQ26_1e40a-pauxDQ/edit)
- [Code setup and reproduction commands](submission/code/README.md)
- [Dataset schema, source and splits](submission/data/README.md)
- [Saved predictions and evaluation commands](submission/output/README.md)

The course archive uses the `data/`, `code/`, and `output/` layout. It
includes the splits, code, gold labels, and per-question outputs used in the
final report and its appendix. The archive is the starting point for rerunning
the evaluation on a CPU. The instructions also document the inputs needed for
GPU training and generation.

## Source tree

| Location | Purpose |
| --- | --- |
| [src/data](src/data/) | Prepare the pinned datasets and parse the model's final answers |
| [milestones/milestone2](milestones/milestone2/) | Evaluation and simple and published probing baselines |
| [milestones/milestone3](milestones/milestone3/) | Train and evaluate the five-seed probing matrix |
| [milestones/milestone4/routing](milestones/milestone4/routing/) | GSM8K routing, replay and online timing |
| [milestones/milestone4/routing_transfer](milestones/milestone4/routing_transfer/) | Replay frozen routing policies on SVAMP |
| [milestones/milestone4/ablation](milestones/milestone4/ablation/) | Rank SAE latents, intervene during prefill, and score the paired behavior changes |
