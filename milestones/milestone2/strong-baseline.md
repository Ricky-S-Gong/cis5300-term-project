# Frozen activation probes

The strong baseline is the raw last-token MLP. It predicts failure from the final prompt-token residual stream after Gemma 3 1B IT decoder layer 13, using zero-based layer indexing. Afzal et al. use final-prompt-token MLP probes to predict chain-of-thought success. [Afzal et al., 2025](https://arxiv.org/abs/2505.24362v2) · [Kantamneni et al., 2025](https://proceedings.mlr.press/v267/kantamneni25a.html)

## Inputs and CPU inference

Use Python 3.12 and install `numpy`, `torch`, and `scikit-learn==1.7.2`. Download the [feature archive](https://drive.google.com/file/d/1M5vX78v6BFayLd7-CJeyHr_KNW_jWXWX/view) and the applicable frozen artifacts.

- [Last-token MLP artifacts](https://drive.google.com/drive/folders/1RsK9QVysWk-jsh1LW9qTRcvPsJDq28AP) contain the `raw-*.pt` and `sae-*.pt` checkpoints and the matching `*-preprocessing.npz` files.

```sh
python strong-baseline.py --archive /path/to/data-prep.zip --artifacts /path/to/m2_last_token_mlp --output raw_mlp_5300.csv
python score.py raw_mlp_5300.csv examples/test_gold.csv
```

Use `--representation sae` for SAE and `--seed 5301` or `--seed 5302` for the other MLP checkpoints.

## Original fitting protocol

- MLPs have hidden widths 128, 64, and 32 with ReLU and dropout 0.15 after the first two hidden layers. Training used AdamW (learning rate 0.001, weight decay 0.0001), binary cross-entropy with logits, batches of 64, and up to 30 epochs. We keep the earliest checkpoint with best development AUROC and stop after five epochs without improvement. Seeds were 5300, 5301, and 5302. We scale by train column maximum absolute values and retain 232 train-active SAE columns.

### Train the MLPs

Use a fresh artifact directory per run. Training fits scaling and selects SAE columns on train, then saves the checkpoint with the best dev AUROC. Pass `--output` to predict on test after training. CPU is the default. Use `--device cuda` to train on an available CUDA GPU.

~~~sh
for representation in raw sae; do
  for seed in 5300 5301 5302; do
    python strong-baseline.py --archive /path/to/data-prep.zip --train \
      --representation "$representation" --seed "$seed" \
      --artifacts "trained/mlp_${representation}_${seed}"
  done
done
~~~

## Test results

All rows are scored on the same 1,319 test IDs. MLP rows with a seed are individual fitted models. The report averages AUROC across three seeds.

| Prediction file | AUROC | AP | Brier | Accuracy |
|---|---:|---:|---:|---:|
| [raw_mlp_5300](examples/raw_mlp_5300.csv) | 0.775901 | 0.673742 | 0.186073 | 0.721001 |
| [raw_mlp_5301](examples/raw_mlp_5301.csv) | 0.779278 | 0.675035 | 0.190805 | 0.709629 |
| [raw_mlp_5302](examples/raw_mlp_5302.csv) | 0.780877 | 0.678001 | 0.186684 | 0.714936 |
| [sae_mlp_5300](examples/sae_mlp_5300.csv) | 0.759282 | 0.649855 | 0.195623 | 0.697498 |
| [sae_mlp_5301](examples/sae_mlp_5301.csv) | 0.750903 | 0.641663 | 0.195895 | 0.703563 |
| [sae_mlp_5302](examples/sae_mlp_5302.csv) | 0.742826 | 0.626384 | 0.201725 | 0.698256 |

| Paired comparison | AUROC difference | 95% CI |
|---|---:|---:|
| SAE minus raw, last-token MLP | -0.0277 | [-0.0443, -0.0101] |
| Raw MLP minus raw last-token logistic | +0.0097 | [-0.0021, 0.0207] |

Intervals use the existing 2,000 paired test-question bootstrap draws with seed 42. For MLP comparisons, each draw averages the three seed-specific AUROCs before subtracting. The two raw last-token classifiers use different scaling.

Among the 1,214 successfully parsed test answers, mean AUROC across MLP seeds is 0.7693 for Raw and 0.7518 for SAE.
