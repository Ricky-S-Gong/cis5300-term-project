# Predictions and gold labels

Start in the root of the extracted archive after the [CPU setup](../code/README.md).
The output directories contain the model predictions and gold labels or answers
needed to recompute the final-report comparisons.

| Location | Contents |
| --- | --- |
| `baselines/` | Majority failure-prediction scores |
| `probing/` | Five-seed dev and test predictions for each probe in the full table, the three reported λ trials, binary failure labels, and the dev lock |
| `gsm8k-routing/` | Per-question 1B/4B outputs, answer correctness, 1B probe risk scores, dev thresholds and the report's online timing traces |
| `svamp-routing/` | Per-question transfer outputs, gold answers, and unchanged GSM8K routing thresholds |
| `joint-ablation/` | All B/C question pairs with parsed answers, gold answers, answer correctness, and the reviewed target-error labels |

Example checks:

```bash
python code/milestones/milestone2/score.py output/baselines/majority.csv output/probing/test_gold.csv
python code/milestones/milestone3/score_report.py output/probing output/probing/test_gold.csv
python code/milestones/milestone3/score_report.py output/probing output/probing/dev_gold.csv --split dev
python code/milestones/milestone4/routing/replay.py output/gsm8k-routing
python code/milestones/milestone4/routing_transfer/score.py output/svamp-routing
python code/milestones/milestone4/ablation/score_report.py output/joint-ablation/test-pairs.jsonl
```

The majority baseline gives AUROC 0.5000 and accuracy 0.6118. The five-seed
probing table gives Raw Last MLP AUROC 0.7788 and Tuned SAE Last logistic
accuracy 0.7198. To reproduce the initial λ sweep, use the same baseline scorer
with each `output/probing/lambda-sweep/seed-5300-lambda-*/dev.csv` and
`output/probing/dev_gold.csv`. The AUROCs for λ = 0.1, 1, and 10 are 0.7355,
0.7352, and 0.7466. GSM8K routing replay gives Raw Last MLP accuracy 75.77% and
4B call rate 31.68% at the 25% dev target. In the joint ablation table, B20
fixes 13 errors and introduces 9, and C20 fixes 11 and introduces 5. The error
rate uses judgeable pairs among eligible, non-disclosed questions. The
accuracy rate always uses the full test set. The training-prevalence figures
use 6,726 training questions per behavior in
`joint-ablation/train-behavior-labels.jsonl`. The labels mark 1,102 wrong
referents (16.4%) and 593 omitted multipliers (8.8%).

The replay scripts also compute diagnostic comparisons from their required
input caches. The submitted answer caches contain both model outputs because
routing and matched random baselines choose between those same outputs.
