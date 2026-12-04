# Milestone 3 failure prediction

The M3 matrix pairs raw activations, frozen Gemma Scope 2 features, and an SAE fine-tuned on GSM8K failure labels with five input/head settings. The main task uses Gemma 3 1B IT prompt-only residual activations from layer 13. The labels and split membership come from the revised M2 archive. All 15 rows use the same train-only maximum-absolute scaling and AdamW head optimizer. Historical M2 checkpoints are recovered separately to verify previously reported metrics. A failure includes an incorrect numeric answer or an unparseable answer.

## Inputs

Use Python 3.10 or later, PyTorch with CUDA, NumPy, scikit-learn 1.7.2, Transformers, safetensors, and huggingface-hub. Place these inputs in a persistent experiment directory outside the Git checkout.

- Save the [M2 feature archive](https://drive.google.com/file/d/1M5vX78v6BFayLd7-CJeyHr_KNW_jWXWX/view) as `cis5300-m3-data.archive`.
- Save the [original question archive](https://drive.google.com/file/d/1qSzlqdChgsf74QUKpKvuO18wimn2RehR/view) as `cis5300-m3-prompts.archive`.
- Put the M2 last-token logistic, Mean32 logistic, and MLP checkpoints in `cis5300-m3-baselines/last`, `cis5300-m3-baselines/mean32`, and `cis5300-m3-baselines/mlp`, respectively. The original artifact links and preprocessing files are documented in the [M2 baseline guides](../milestone2/README.md).

## Reproduce

From the repository root, set `M3_WORKSPACE` to the experiment directory and use GPU indices available on the host. This command launches independent experiments as devices become available. It extracts ordered features once and verifies them against the corresponding M2 cached features. An authenticated Hugging Face session can read the pinned Gemma 3 checkpoint. The optional `--gemma` path selects a local checkpoint and still requires feature parity with M2.

```sh
python milestones/milestone3/results.py "$M3_WORKSPACE" recover
python milestones/milestone3/matrix.py "$M3_WORKSPACE" --gpus 0,1,2,3,4 --stage all
python milestones/milestone3/results.py "$M3_WORKSPACE" dev
python milestones/milestone3/matrix.py "$M3_WORKSPACE" --gpus 0,1,2,3,4 --stage test
python milestones/milestone3/results.py "$M3_WORKSPACE" test
```

New raw and frozen logistic jobs use a separate two-worker CPU queue. Test replay uses the device recorded in the training configuration. The published M3 runs were trained and evaluated on A100s.

Use `--stage cached` to train the vector-based raw and frozen probes and last-token SAE fine-tuning while ordered inputs are being prepared. Use `--stage remaining` after separately preparing the ordered data. A completed split has a metric JSON, a prediction CSV and, for training, a checkpoint. Relaunching the same stage skips completed runs. Preserve the original inputs and configuration when resuming.

`ranking.json` records the dev-selected winner. `dev-summary.csv` and `test-summary.csv` contain AUROC, average precision, Brier score and accuracy at probability threshold 0.5. `contrasts.json` gives paired question-level AUROC differences and 95% bootstrap intervals. Classifier accuracy measures whether the probe predicted model failure correctly. The parsed-only AUROC is a secondary analysis.


## Restore archived checkpoints

Archived `model.pt.zst` files are losslessly compressed with Zstandard. The packing tool uses the pinned official SAE weights as a reference for SAE tensors. Install `zstd` and place the official `params.safetensors` at the path passed as the first argument. Extract the desired archived run directory, then restore the checkpoint into that run's matching output directory.

```sh
python milestones/milestone3/checkpoints.py "$M3_WORKSPACE/sae.safetensors" "$M3_WORKSPACE" "$M3_WORKSPACE/packed" \
  --restore /path/to/model.pt.zst /path/to/run/model.pt
```

Run `train.py --test` with the representation, window, head, and other arguments from the recovered run's `config.json` to reproduce its predictions.

The [Milestone 3 Drive directory](https://drive.google.com/drive/folders/1wZKYyyGSIEEW-oMQglggG_Tj1nWTnClW) contains the predictions, metric summaries, paired intervals, and packed checkpoints. For split checkpoint archives, download all files sharing the same `.tar.part-` prefix and concatenate them in suffix order before extracting.

```sh
cat tuned-last32-lstm-checkpoints.tar.part-* > tuned-last32-lstm-checkpoints.tar
tar -xf tuned-last32-lstm-checkpoints.tar
```


## Additional seeds

After locking the original model ranking and SAE loss weights, run the same configurations with seeds 5303 and 5304. These runs add a robustness comparison to the original three-seed analysis.

```sh
python milestones/milestone3/matrix.py "$M3_WORKSPACE" --gpus 0,1,2,3,4 --stage extra
python milestones/milestone3/results.py "$M3_WORKSPACE" dev --extended
python milestones/milestone3/results.py "$M3_WORKSPACE" test --extended
```

The extended summaries use the `five-seed-` filename prefix. Standard deviations describe the variation across fitted seeds. Paired 95% intervals resample questions while holding the fitted probes fixed.
