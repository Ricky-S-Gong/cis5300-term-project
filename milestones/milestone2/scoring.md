# Scoring Gemma failure predictions

Gold labels use $y_i=1$ for an incorrect or unparseable answer and $y_i=0$ for a correct answer. Predictions use `id,p_failure`. Gold labels use `id,failure`. IDs must be unique and match across files. Each score $p_i$ must be a finite probability in $[0,1]$.

Failure AUROC gives full credit when a failure scores above a success and half credit for ties. Let $P$ be the set of failures and $N$ the set of successes. [Hanley and McNeil, 1982](https://doi.org/10.1148/radiology.143.1.7063747)

$$
\mathrm{AUROC}=\frac{1}{|P||N|}\sum_{i\in P}\sum_{j\in N}
\left(\mathbf{1}[p_i>p_j]+\frac{1}{2}\mathbf{1}[p_i=p_j]\right).
$$

At distinct score thresholds in descending order, let $q_k$ and $r_k$ be precision and recall, with $r_0=0$. [Davis and Goadrich, 2006](https://doi.org/10.1145/1143844.1143874)

$$
\mathrm{AP}=\sum_k (r_k-r_{k-1})q_k.
$$

Brier score measures squared probability error. Accuracy uses a failure threshold of $0.5$. [Brier, 1950](https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2)

$$
\mathrm{Brier}=\frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)^2,
\qquad
\mathrm{Accuracy}=\frac{1}{n}\sum_{i=1}^{n}\mathbf{1}[\mathbf{1}[p_i\geq 0.5]=y_i].
$$

Install `scikit-learn==1.7.2` and run from the submission directory.

```sh
python score.py examples/raw_mlp_5300.csv examples/test_gold.csv
```

```json
{
  "n": 1319,
  "failure_auroc": 0.7759012933705081,
  "failure_ap": 0.6737423829959384,
  "brier": 0.18607318081349333,
  "accuracy": 0.7210007581501138
}
```
