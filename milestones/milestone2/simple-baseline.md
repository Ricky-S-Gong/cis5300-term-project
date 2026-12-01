# Simple baselines

## Majority class

The majority-class baseline assigns each test ID the training failure rate.

$$
\hat p_{\mathrm{failure}}=\frac{2465}{6726}\approx0.3665.
$$

At the $0.5$ threshold, every prediction is success.

Download [data-prep.zip](https://drive.google.com/file/d/1M5vX78v6BFayLd7-CJeyHr_KNW_jWXWX/view). Prediction uses Python's standard library. Install `scikit-learn==1.7.2` for scoring.

```sh
python simple-baseline.py --archive /path/to/data-prep.zip --output majority.csv
python score.py majority.csv examples/test_gold.csv
```

The bundled [majority predictions](examples/majority.csv) start with:

```csv
id,p_failure
gsm8k-test-00000,0.3664882545346417
gsm8k-test-00001,0.3664882545346417
```

On 1,319 test examples, the scorer gives AUROC **0.5000**, AP **0.3882**, Brier **0.2380**, and accuracy **0.6118**.

## Logistic regression

The four logistic probes pair Raw or SAE features with the last token or Mean32. Mean32 averages the feature vectors for up to 32 final non-padding prompt tokens. SAE features are encoded before averaging.

Logistic probes use L2 regularization, a fitted intercept, and train standard-deviation scaling without centering. Each selects $C\in\{0.01,0.1,1,10\}$ by dev AUROC with ties going to the smaller $C$. Every probe selected $C=0.01$. Last-token models use Newton-CG and retain all 16,384 SAE columns. Mean32 models use L-BFGS and keep 8,385 train-active SAE columns.

Install `numpy`, `scipy`, `joblib`, and `scikit-learn==1.7.2`. [Last-token logistic artifacts](https://drive.google.com/drive/folders/1tQ-cBLBg2_bCfbzQIkpGTejiITlsyDvQ) and [mean32 logistic artifacts](https://drive.google.com/drive/folders/1X4TE7YFrfrXkYBWwSFpCWCfeBnKJI4xG) each contain one `frozen_models.joblib` with the two fitted estimators and their preprocessing.

~~~sh
python simple-baseline.py --archive /path/to/data-prep.zip --model logistic --representation raw --window last --artifacts /path/to/m2_last_token_logistic --output raw_last.csv
python score.py raw_last.csv examples/test_gold.csv
~~~

For SAE, use `--representation sae`. For Mean32, use `--window mean32` and the Mean32 artifact directory.

### Train the logistic probes

Use a fresh artifact directory for each window and representation. The script fits on train, selects by dev AUROC, and saves the selected estimator and its preprocessing. Pass `--output` to predict on test after training.

~~~sh
for window in last mean32; do
  for representation in raw sae; do
    python simple-baseline.py --archive /path/to/data-prep.zip --model logistic --train \
      --window "$window" --representation "$representation" \
      --artifacts "trained/logistic_${window}_${representation}"
  done
done
~~~

### Test results

| Prediction file | AUROC | AP | Brier | Accuracy |
|---|---:|---:|---:|---:|
| [raw_last_logistic](examples/raw_last_logistic.csv) | 0.768967 | 0.666987 | 0.188698 | 0.717210 |
| [raw_mean32_logistic](examples/raw_mean32_logistic.csv) | 0.757975 | 0.654586 | 0.194762 | 0.704321 |
| [sae_last_logistic](examples/sae_last_logistic.csv) | 0.762900 | 0.657043 | 0.191126 | 0.708112 |
| [sae_mean32_logistic](examples/sae_mean32_logistic.csv) | 0.653162 | 0.539979 | 0.283174 | 0.642153 |

| Paired comparison | AUROC difference | 95% CI |
|---|---:|---:|
| SAE minus raw, last-token logistic | -0.0061 | [-0.0261, 0.0131] |
| SAE minus raw, mean32 logistic | -0.1048 | [-0.1353, -0.0753] |

Intervals use 2,000 paired test-question bootstrap resamples with seed 42. On the 1,214 successfully parsed test answers, Raw and SAE AUROC are 0.7620 and 0.7612 for last-token logistic, and 0.7554 and 0.6499 for Mean32 logistic.
