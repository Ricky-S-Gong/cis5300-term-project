# GSM8K routing from Gemma 3 1B IT to 4B IT

See [the completed experiment results](RESULTS.md) for the accuracy, paired comparisons and online measurements.

The three fixed M3 probes are Raw Mean32 + MLP (dev AUROC winner), Raw Last + MLP (reported test AUROC winner), and Tuned SAE Last + logistic (reported test accuracy winner, λ = 10). The experiment reuses seeds 5300–5304 and the original 6,726 / 747 / 1,319 GSM8K split. M2 and M3 already evaluated the GSM8K test split. The 10%, 25%, and 50% targets, comparisons, and inference configuration are fixed before running the routing test.

Each model gets the original user prompt and its own chat template. Greedy generation ends at EOS or 2,048 new tokens. The verified parser bundled in the M2 archive scores the response with exact numeric comparison. An unparseable output counts as incorrect. Layer 13 (zero-indexed) supplies the last or mean of the last 32 valid prompt states. The trained SAE contributes only the JumpReLU encoder. M3's train-fitted scaling and positive-class prior correction are applied once.

The router scores the prompt after the first Hugging Face forward pass and before greedy token selection. If the request stays with 1B, the same generation call continues with its existing KV cache. If it escalates, the callback stops that call and sends the original question through 4B's chat template.

## Run on Spruce

The project uses the existing M3 virtual environment (PyTorch 2.6.0+cu124 and Transformers 4.56.2), CUDA, and an A100. Point the command at the M3 workspace and the two local model directories. The M3 workspace must include both input archives and the paths in the M3 dev lock. The 1B revision is `dcc83ea841ab6100d6b47a070329e1ba4cf78752`. The 4B official revision is `093f9f388b31de276ce2de164bdc2081324b9767`. Spruce uses a pinned Unsloth mirror at `bf46152c47f5dd20b896357cb51abc4c03b8ee8c` with the same two official Git LFS weight pointers. Record mirror provenance as `source.json` inside the local model directory.

Run from the separate M4 workspace. Set `ROUTING` to the absolute path of this directory in the synced repository. The initial pilot commands use batch size 8. A second pilot run on dev with `--batch-size 24` and `--output "$M4_OUTPUT/test-batch-pilot"` for each model can qualify a larger offline test batch. The lock records the dev and test batch sizes separately and verifies that the remaining generation settings match. The launcher checks that pilot artifacts exist and the listed GPUs have no CUDA compute processes before each stage.

```bash
export ROUTING=/path/to/repo/milestones/milestone4/routing
export M3_WORKSPACE=/home/gong8/Projects/cis5300-m3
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

On dev the pilot checks token-level parity with ordinary 1B generation and compares scores against M3. The full dev generation pass compares output, parsed answer, and correctness with M2. M2 used Transformers 5.23.0, PyTorch 2.9.1+cu128, and A100-SXM4-40GB. Spruce runs a fresh generation pass for both models and archives its own results. It uses float32 and eager attention, with TF32 disabled for both Gemma models. Probe scoring uses the original M3 `high` float32 matmul precision. The tuned SAE pads the encoder matrix to at least eight rows to preserve its CUDA matrix multiplication path for single requests. Dummy rows are discarded before classification.

`routing-lock.json` binds the dataset, code, generation configurations and the 15 checkpoint hashes. Each probe and seed gets a dev order statistic at each target, rounded to the nearest call. At an exact score tie, ascending salted SHA-256 of the ID decides the order. The boundary applies independently to each test request. Generation caches contain atomic per-ID files. Restart with the same batch size, dataset order and shard layout to resume. Fixed batches preserve the padding context after interruption.

## Dev checks on Spruce

All 15 selected checkpoint SHA-256 values matched the M3 dev lock. The Drive formal archive's 15 dev probability files matched the Spruce CSVs after applying the M3 prior correction once to the Spruce values.

In the first eight dev questions, the 1B output text, parsed answers, and correctness labels all matched M2. Enabling the router's prefill callback preserved ordinary greedy tokens for the batch and the two singleton checks. The largest absolute difference from M3's corrected probabilities in these checks was 0.00005435. The first pilot reproduced a 0.038 difference with the original frozen checkpoints and archived features when probe matmul used `highest`. M3's `high` setting with its original batch size of 64 reproduced the saved dev probabilities exactly from those archived features. The SAE's minimum matrix row count preserves the batched encoder path when serving one request.

## Replay and timing

Replay uses one cached answer per model and question across all five probe seeds. A seeded random ordering independently supplies exactly as many 4B calls as each corresponding probe and seed. It sees the number of calls and the test IDs. The paired percentile bootstrap draws 10,000 samples of questions and retains all five seeds' outcomes for each strategy on each sampled question. The intervals use per-comparison α = 0.05.

Online timing uses one process and batch size 1 on a single A100. It uses seed 5300 for all three 25% routers, three separate warmups per policy, and the same 48 test questions selected by a fixed hash. Each baseline loads its own model. Each router keeps both models and its probe resident. The end-to-end wall clock includes tokenization, GPU work, scoring, generation, decoding, and answer parsing. The reported final-generation bucket includes remaining request overhead. Memory is PyTorch allocated memory. The summary gives the average starting allocation, mean per-request maximum allocation, and highest request maximum, including resident weights. CUDA synchronizes at request boundaries and around the first prefill and probe stages.

Extract the routing archive, install NumPy, scikit-learn, and Matplotlib, then run the replay with the repository checkout used for the experiment.

```bash
python milestones/milestone4/routing/replay.py /path/to/extracted/results
```

The test caches include the question, gold answer, generated text, parse result and correctness. The 1B cache also includes all 15 risk scores. The decision JSONL links each policy, seed and budget to the chosen answer by question ID. The replay regenerates the accuracy and call-rate table, per-seed table, paired intervals and budget figure. It also reads online measurements for the latency table and figure when available.
