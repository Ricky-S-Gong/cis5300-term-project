# Joint SAE ablation on GSM8K

The final report presents **wrong referent (B)** and **omitted multiplier (C)**.
For each behavior, the top 10, 20, or 30 train-ranked SAE latents are zeroed
together at the last valid prompt token in layer 13. Full SAE reconstruction
at the same position serves as the baseline.

| File | Purpose |
| --- | --- |
| `screen_other_behaviors.py`, `screen_multipliers.py` | Surface candidate training examples for review |
| `BEHAVIORS.md`, `review-prompts.yaml` | Behavior definitions, review protocol, and reconstructed judge prompt |
| `formal_train.py`, `behaviors.py` | Assemble train annotations and rank candidate latents |
| `joint_ab.py`, `run.py` | Freeze and run the interventions with the shared generation helpers |
| `joint_ab_review.py` | Blind review and statistical analysis of paired outputs |
| `score_report.py` | Recompute the six published table rows from the included test records |

Top 20 has the largest observed net decrease for both behaviors. Top 30 has
the largest final-answer accuracy increase. For details and a CPU replay
command, see the [output guide](../../../submission/output/README.md).

For a fresh run, configure the [routing workspace](../routing/README.md).
Prepare train and test opportunities and the reviewed train solutions following
`BEHAVIORS.md`. After producing the train activation cache and ranks for B
and C, use the following commands from the experiment workspace with this
directory set in `ABLATION`.

```bash
python "$ABLATION/joint_ab.py" supervise behavior-study behavior-study-joint-bc --behaviors B C
python "$ABLATION/joint_ab_review.py" primary behavior-study behavior-study-joint-bc --batch 001
```

Apply the labeling protocol to the blinded packets. Save the keyed
`primary-labels-*.json`, `independent-labels-*.json`, and
`adjudication-labels-*.json` files before the corresponding scoring step.
The archive's B and C locks were created separately. To resume those exact
runs, use their byte-for-byte source and checkpoints rather than a newly
combined workspace. The local `archive/` directory is excluded from Git and
the submission package.
