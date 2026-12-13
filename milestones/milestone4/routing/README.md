# Routing on GSM8K

The router scores the question during Gemma 3 1B IT's prompt prefill. If the
score is below the cutoff, 1B keeps answering with its existing KV cache.
Otherwise, Gemma 3 4B IT answers the original question using its own chat
template. Both models decode greedily with a 2,048-token limit.

We use Raw Mean32 MLP, Raw Last MLP, and Tuned SAE Last logistic (λ = 10).
For each probe and seed, the 10%, 25%, and 50% cutoffs are set on dev.
The 25% cutoff is the main comparison. [Final results](RESULTS.md)

## Recompute the tables

From the repository root, run the following against the extracted
`output/gsm8k-routing` directory. The
[submission setup](../../../submission/code/README.md) lists the Python
dependencies.

```bash
python milestones/milestone4/routing/replay.py /path/to/gsm8k-routing
```

The script reads one saved 1B answer and one saved 4B answer per question.
For each seed, the random baseline sends the same number of questions to 4B
as the corresponding probe. The bootstrap resamples questions and keeps the
five seed results together. The script also summarizes the saved online
timing measurements when it finds them.

## Generate new answers on Spruce

Spruce is the remote server where we ran our GPU experiments. On Spruce, use
the M3 environment with PyTorch 2.6, CUDA 12.4, and Transformers 4.56.2.
The M3 workspace needs both input archives and the checkpoints from the M3
dev lock. The model directories should match
[the recorded revisions](examples/routing-lock.json).
On Spruce, we used an Unsloth mirror of the official 4B weights. For that
setup, put the mirror's source information in `source.json` in the model
directory.

Start in a separate M4 workspace and replace the example paths and GPU
numbers with the ones available to you.

```bash
export ROUTING=/path/to/repo/milestones/milestone4/routing
export M3_WORKSPACE=/path/to/cis5300-m3
export SMALL_MODEL="$M3_WORKSPACE/gemma-mirror"
export LARGE_MODEL="$PWD/gemma-4b"
export M4_OUTPUT="$PWD/results"
export PYTHON="$M3_WORKSPACE/.venv/bin/python"

CUDA_VISIBLE_DEVICES=0 "$PYTHON" "$ROUTING/run.py" pilot --model 1b \
  --m3 "$M3_WORKSPACE" --small "$SMALL_MODEL" --large "$LARGE_MODEL" --output "$M4_OUTPUT"
CUDA_VISIBLE_DEVICES=4 "$PYTHON" "$ROUTING/run.py" pilot --model 4b \
  --m3 "$M3_WORKSPACE" --small "$SMALL_MODEL" --large "$LARGE_MODEL" --output "$M4_OUTPUT"
tmux new-session -d -s cis5300-routing \
  "bash '$ROUTING/run_spruce.sh' > routing.log 2>&1"
```

The dev pilots check that the probe leaves 1B generation unchanged. The pilots
use batch size 8. To check the larger offline test batch used in our run,
repeat both pilots with `--batch-size 24` and
`--output "$M4_OUTPUT/test-batch-pilot"` before starting the launcher.
Keep the same data order and batch settings if you resume from saved outputs.

For online timing, we ran each policy on the same 48 questions with batch
size one on an A100. Each policy had three warmup requests. The measured time
includes tokenization, the probe, decoding, and answer parsing.
