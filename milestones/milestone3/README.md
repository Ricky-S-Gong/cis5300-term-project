# CIS 5300 Milestone 3 submission

- [One-page report](report.pdf) and [LaTeX source](main.tex) · [Overleaf project](https://www.overleaf.com/project/6b12f1e28d7a6b94ccff5486)
- [Google Slides draft with presenter notes](https://docs.google.com/presentation/d/1jzw7_a4VsGwvJ6w0AtLrwmTQCIbpr0fPsiw29v63z0M/edit)
- [Test results](examples/test-summary.csv) · [Paired test AUROC comparisons](examples/test-contrasts.json) · [Dev selection lock](examples/dev-lock.json)

## Extension summary

We extended the last-token baseline by comparing Mean32 and ordered Last32 probes on raw, frozen SAE, and task-tuned SAE inputs. We fine-tuned the SAE with normalized reconstruction error and balanced failure prediction, then evaluated 15 configurations over five seeds on GSM8K test. Raw Last + MLP achieved the highest test AUROC (0.7788), while tuned SAE Last + logistic achieved the highest test accuracy (0.7198).

## Evaluation

The test table averages five seeds per configuration. All heads were trained with balanced BCE. The positive-to-negative loss weight ratio is 4,261/2,465, computed solely from train labels. The probabilities in the bundled prediction CSVs already include the inverse odds correction for this training weight. Read the threshold from `examples/dev-lock.json` when computing report accuracy. The `results.py` scorer defaults to a 0.5 threshold and reproduces AUROC, AP, and Brier directly.

Checkpoints were selected by dev AUROC. One threshold per configuration was selected to maximize mean dev accuracy across the five fitted seeds. The lock records fixed thresholds and checkpoint hashes. The test runner verifies these hashes before reading test. The test set is the same one used in earlier M2 and M3 evaluations.

## Reproduce

Install PyTorch 2.6, NumPy, scikit-learn 1.7.2, Transformers 4.56.2, safetensors, and huggingface-hub. CUDA is needed for the neural and SAE-tuned fits. Raw and frozen logistic probes run on CPU.

1. Save the [revised M2 features and labels](https://drive.google.com/file/d/1M5vX78v6BFayLd7-CJeyHr_KNW_jWXWX/view) and [question prompts](https://drive.google.com/file/d/1qSzlqdChgsf74QUKpKvuO18wimn2RehR/view) as `cis5300-m3-data.archive` and `cis5300-m3-prompts.archive` in your experiment workspace.
2. Set `M3_WORKSPACE` to that directory. Copy `examples/extended-selection.json` there. It fixes the original dev-selected SAE loss weights and all run identifiers. Use `prepare.py` to generate train and dev ordered activations and obtain the Gemma Scope 2 checkpoint. Test activations are generated during the test stage after the checkpoint and threshold lock is verified. The model download requires a Hugging Face account with access. A compatible local checkpoint may be supplied with `--model`.
3. Train and lock the dev choices first, then evaluate test.

Run the commands from the directory containing this README (`milestones/milestone3/` in Git). The full [submission ZIP](https://drive.google.com/file/d/1rv_aOCFz7rIpHif7DvqJhkWd8TQYU5HY/view) also includes the per-question predictions used in the scoring example.

```sh
export M3_WORKSPACE=/path/to/experiment
cp examples/extended-selection.json "$M3_WORKSPACE/"
python prepare.py "$M3_WORKSPACE/cis5300-m3-data.archive" \
  "$M3_WORKSPACE/cis5300-m3-prompts.archive" "$M3_WORKSPACE/sequences"
python matrix.py "$M3_WORKSPACE" --stage dev --gpus 0,1,2,3,4
python matrix.py "$M3_WORKSPACE" --stage test --gpus 0,1,2,3,4
```

To score an included test run, use its configuration threshold from the dev lock. This example uses the locked threshold for raw Last + MLP:

```sh
python results.py examples/runs/raw-last-mlp/seed-5300-lambda-1/test.csv \
  examples/test_gold.csv --threshold 0.3940112297345716
```
