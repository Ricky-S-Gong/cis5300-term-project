# CIS 5300 Milestone 3

See the one-page report (report.pdf) and the [draft slides with speaker notes](https://docs.google.com/presentation/d/1jzw7_a4VsGwvJ6w0AtLrwmTQCIbpr0fPsiw29v63z0M/edit).

We fine-tuned the Gemma Scope SAE to reconstruct prompt activations and predict whether Gemma would get a GSM8K question wrong. Across five seeds, the best raw probe had the highest test AUROC (0.7788), and the tuned SAE with last-token logistic regression had the highest test accuracy (0.7198).

## Setup

Use Python 3.10 or newer and a CUDA-capable GPU. Install PyTorch 2.6 with CUDA support, then install the other dependencies:

    python -m pip install numpy scikit-learn==1.7.2 transformers==4.56.2 safetensors huggingface-hub

Sign in to Hugging Face with an account that can download Gemma 3 1B IT and Gemma Scope 2 1B IT. The experiment driver runs the raw and frozen SAE logistic probes on CPU.

Create an experiment directory and download these two inputs into it:

- [M2 features and labels](https://drive.google.com/file/d/1M5vX78v6BFayLd7-CJeyHr_KNW_jWXWX/view), saved as cis5300-m3-data.archive
- [GSM8K prompts](https://drive.google.com/file/d/1qSzlqdChgsf74QUKpKvuO18wimn2RehR/view), saved as cis5300-m3-prompts.archive

## Run the experiments

Run these commands from the folder containing this README. Replace the workspace path and use a comma-separated GPU list such as 0,1 for two GPUs.

    export M3_WORKSPACE=/path/to/experiment
    cp examples/extended-selection.json "$M3_WORKSPACE/"
    python prepare.py "$M3_WORKSPACE/cis5300-m3-data.archive" \
      "$M3_WORKSPACE/cis5300-m3-prompts.archive" "$M3_WORKSPACE/sequences"
    python matrix.py "$M3_WORKSPACE" --stage dev --gpus 0
    python matrix.py "$M3_WORKSPACE" --stage test --gpus 0

The JSON file supplies the five seeds and previously selected SAE loss weights. The dev stage selects checkpoints and fixes one accuracy threshold per configuration. The test stage verifies those checkpoints before evaluating on test. Look for balanced-m3/test-summary.csv in the experiment directory for five-seed test AUROC, average precision, Brier score, and accuracy.
