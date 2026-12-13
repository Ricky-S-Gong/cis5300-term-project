# Before the Answer: What Prompt Activations Reveal About Math Reasoning Failures

Ricky Gong, Eric Gu, Allan Meng, and Jerry Li

University of Pennsylvania · CIS 5300 · Fall 2026

Can we tell which math problems Gemma 3 will get wrong while it is still
reading the question? We trained probes on Gemma's prompt activations, used the
scores to decide when to call a larger model, and turned off groups of sparse
autoencoder (SAE) features to see which reasoning steps changed.

- The raw last-token MLP ranked GSM8K failures best (0.7788 AUROC). The
  task-tuned SAE with a last-token logistic probe had the highest classification
  accuracy (71.98%).
- At the 25% development target, Raw Last MLP routed 31.68% of GSM8K test
  questions to 4B. Accuracy rose from 61.18% with 1B alone to 75.77%.
  The same routing thresholds also improved accuracy over 1B alone on SVAMP.
- Zeroing the top 20 features gave the largest observed drop in both target
  errors. Zeroing the top 30 gave the largest gains in final-answer accuracy.
  The target-error changes were statistically inconclusive.

## Start here

- [Paper](https://www.overleaf.com/project/6b1837d5836f695aa02041ca)
- [Slides](https://docs.google.com/presentation/d/1RoyECZYTf2lBt81zUnGoLzAGEqIQ26_1e40a-pauxDQ/edit)
- [Run the evaluation](submission/code/README.md)
- [Data and split sizes](submission/data/README.md)
- [Saved predictions and expected scores](submission/output/README.md)

The course ZIP includes the data, code, and saved answers used in the paper.
You can rerun the scoring on a CPU. For a new training or generation run, see
the setup instructions for the experiment you want below. We used Spruce, a
remote server with NVIDIA A100 GPUs, for training and model inference.

| Where | What to look for |
| --- | --- |
| [src/data](src/data/) | Dataset preparation and answer parsing |
| [Milestone 2](milestones/milestone2/) | Baselines and the scoring script |
| [Milestone 3](milestones/milestone3/) | Training and scoring the five-seed probes |
| [GSM8K routing](milestones/milestone4/routing/) | Thresholds, replay, and online timing |
| [SVAMP transfer](milestones/milestone4/routing_transfer/) | Reuse the GSM8K routers on SVAMP |
| [Joint ablation](milestones/milestone4/ablation/) | Feature ranking, interventions, and scoring |

[Model and prompt setup](docs/experiment.md)
