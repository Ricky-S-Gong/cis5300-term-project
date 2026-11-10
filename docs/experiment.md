# Main experiment configuration

The main experiment routes from Gemma 3 1B IT to Gemma 3 4B IT. Probes use only 1B prompt representations before answer generation to predict whether the 1B model will fail. Both language models and the SAE remain frozen. This supersedes the original proposal's 4B-to-12B model pair and its 4B layer-17 configuration.

Updated after the November 10, 2026 meeting with Yihao Li. The immediate goal is a reproducible evaluation pipeline and baseline probes, not a complete routing system. See the [Milestone 2 execution plan](milestone2-plan.md) for the experiment order and submission checklist.

## Scope after the mentor meeting

- Start with logistic regression on raw activations and on SAE features. Treat SAE performance as an open question. A raw-activation MLP is the next capacity control, after these two runs work.
- Keep last-prompt-token extraction as the main configuration. Compare mean pooling and LSTM probing on the same final-32-prompt-token window. Do not run single-step LSTMs or middle/question-end token ablations. All candidate inputs must precede the first generated token.
- Use failure prediction for the main routing experiment. There is no 4B activation probe or third escalation tier. A separate learned benefit predictor is deferred; paired 1B/4B answers are still necessary to evaluate whether escalation helps.
- Use the fixed answering protocol directly, without a separate pilot. Multiple generation seeds are useful for sampling experiments, not as independent repeated observations of a greedy answer.

The meeting notes' approximately 40–50% 1B accuracy is a planning estimate, not a measured project result. Also, Kantamneni et al.'s reported mean AUROC change of -0.003 concerns adding SAE candidates to a baseline model-selection toolkit; it is not a direct SAE-versus-MLP result for our setup.

## Data and correctness labels

Keep the M1 splits unchanged: GSM8K train 6,726, dev 747, official test 1,319; SVAMP transfer 1,000. The official GSM8K train pool contains 7,473 questions before our train/dev split. Use train for fitting, dev for all model and protocol comparisons, and no SVAMP results for tuning.

The primary probe target is `failure = 1 - correct_1b`. Correctness is specific to the frozen model and answering protocol, not an intrinsic difficulty label. Use this initial user message with each model's own instruction template:

```text
Solve the problem step by step. End with Final answer: <number>.

{question}
```

Main decoding is greedy (`do_sample=False`) with fixed `max_new_tokens=2048`. There is no separate pilot stage. Save termination reasons and report truncation rates during the formal runs. Freeze the prompt, parser, and generation configuration before producing labels; any protocol change invalidates incompatible cached outputs. Never adjust the protocol based on test results. The 4B model is reserved for later routing experiments and is not required for M2.

Parse only the final answer marker, using an explicitly tested numeric grammar and exact numeric comparison with the gold answer. Save the original output, parsed answer, `parse_ok`, and `truncated` separately from correctness. An unparseable answer counts as incorrect in the main end-to-end label; report parsing and truncation rates so format failures are visible. Do not silently drop these rows or guess the answer from intermediate reasoning.

For a later sampling robustness check, fix temperature, top-p, token cap, and a recorded list of seeds. All runs of a question stay in its existing split. Keep this separate from the primary greedy labels; do not mix per-run binary outcomes with per-question mean success rates. Probe fitting seeds and generation seeds serve different purposes.

## Probe comparisons and evaluation

1. **Simple baseline:** learn the training-set failure rate and majority label; output the same probability and label for every evaluation question.
2. **Raw literature baseline:** L2-regularized logistic regression on the 1B raw layer-13 vector, adapting the pre-generation linear success-probe approach of [Lugoloobi et al.](https://arxiv.org/abs/2602.09924v4). Predicting failure reverses the success probability. This is an adaptation to a different model and dataset setup, not a claim to reproduce their numerical results.
3. **SAE literature-inspired baseline:** use the same labels, token position, data IDs, and regularization search budget with logistic regression on the corresponding SAE features. [Kantamneni et al.](https://proceedings.mlr.press/v267/kantamneni25a.html) establish SAE probing as a tested method, but use feature selection and L1 logistic regression. Our full-feature L2 comparison is an adaptation, not an exact reproduction. Record active-feature counts and convergence; neither raw nor SAE is assumed to be stronger in our task.
4. **Follow-up controls:** raw/SAE MLP probes, then mean pooling and ordered LSTM probes using the same final 32 non-padding prompt positions (or all valid positions for shorter prompts). Encode SAE features per token before pooling or sequence input. Use masking for variable lengths. Skip single-step LSTMs, flattened sequence classifiers, and middle/question-end token ablations. Defer these extensions and broad layer searches until the baseline pipeline is complete.

Use failure AUROC as the primary ranking metric, with failure average precision (state this convention rather than ambiguous trapezoidal AUPRC), Brier score, and thresholded classification accuracy. Report the failure prevalence and underlying 1B answer accuracy separately. Fit scalers and any feature selection on train only; choose regularization and thresholds on dev only. A constant score has AUROC 0.5 when both classes occur. Report single-class AUROC as undefined rather than inventing a number.

M2 requires a test score for the simple baseline. After freezing all M2 settings, run one planned GSM8K test evaluation for the simple baseline and the completed raw/SAE baselines. Archive those outputs; use dev for subsequent extensions rather than iterating on test scores. SVAMP remains reserved for final transfer evaluation. M2 is therefore a documented baseline test evaluation, not a claim that test scores remain completely unseen until the final report.

For later routing, compare 1B-only, 4B-only, random escalation, and probe-ranked escalation at the same escalation rates. Count both 1B-wrong/4B-right repairs and 1B-right/4B-wrong regressions. Measure prefill, SAE/probe, and generation cost consistently. A failure predictor can be useful without a second learned benefit target, but its routing gains must still be measured with paired answers.

## Verified SAE configuration

| Setting | Selected value |
| --- | --- |
| Small model | `google/gemma-3-1b-it` |
| Small model revision observed | `dcc83ea841ab6100d6b47a070329e1ba4cf78752` |
| Escalation model | `google/gemma-3-4b-it` |
| SAE repository | `google/gemma-scope-2-1b-it` |
| SAE revision checked | `b0fa29457c3601df0a70c48a15534c738d7c10e0` |
| SAE directory | `resid_post/layer_13_width_16k_l0_medium` |
| Current SAELens release | `gemma-scope-2-1b-it-res` |
| SAE ID | `layer_13_width_16k_l0_medium` |
| Architecture | JumpReLU |
| Layer | 13, zero-indexed, the 14th decoder block |
| Hugging Face activation site | `model.layers.13.output` |
| TransformerLens equivalent | `blocks.13.hook_resid_post` |
| Input dimension | 1,152 |
| Feature count | 16,384 |
| Target L0 | 60, a training target; observed prompt sparsity must be measured |
| Loader activation normalization | `none` |
| Loader applies decoder bias to input | `False` |

The default uses 16K features to keep the course experiment manageable. Layer 13 is an available mid-depth checkpoint, chosen as the starting configuration. Its predictive quality remains an empirical question. Select any layer or width ablation using development data only.

## Activation extraction and preprocessing

Use the small model's own instruction chat template with the generation prompt enabled. Extract the last non-padding prompt position, including the assistant prefix supplied by that template. Locate this position from the attention mask so both left and right padding are handled correctly. Do this before any generated answer token enters the input.

Capture the decoder block output after layer 13, before the model's final normalization. With Hugging Face hidden-state tuples, embedding output is entry 0, so layer-13 output corresponds to entry 14. Prefer a block-output hook and verify equivalence to that entry to avoid an off-by-one error. The raw-state baseline receives exactly the same 1,152-dimensional vector.

Use the official Gemma 3 SAE conversion in SAELens and its `encode` method. The verified loader sets `normalize_activations="none"` and `apply_b_dec_to_input=False`, and preserves the checkpoint encoder weights, biases, and JumpReLU thresholds. Pass unstandardized residual activations to this encoder, casting to the SAE dtype as needed. Training-only scaling for the downstream logistic probe belongs after SAE encoding, with a separate train-fitted scaler for the raw-state baseline.

For the initial experiment, extract small-model activations with unquantized weights using a precision supported by the assigned GPU. Record the actual precision. Cache outputs for each model in separate runs so both models need not occupy GPU memory simultaneously. Freeze the prompt, generation settings, and answer parser before producing full labels. Any later quantization experiment must use separately identified outputs and activation caches.

## Runtime validation

The configuration and matrix dimensions have been verified from upstream metadata and the safetensors header. Full model inference and numerical SAE validation have not yet run.

During the formal extraction job, load the pinned small model and SAE and check that their model names, activation dimension, and hook agree. Assert encoder shape `(1152, 16384)` and decoder shape `(16384, 1152)`. Check finite activations and encoded features throughout extraction; record observed L0 and reconstruction error against a train-fitted mean-activation baseline. These are runtime validation checks, not a separate experiment stage. Compare hook outputs with hidden-state entry 14 and compare each prompt's selected activation between padded and unpadded execution. Record the installed Transformers and SAELens versions, exact 4B revision, precision, and GPU alongside the cache. The SAE/model checkpoint metadata match has passed; these numerical checks remain required before treating extracted features as validated.

GSM8K and SVAMP split memberships are unchanged by the model-pair change. Generate new correctness labels for the selected models. Follow the M2 test-evaluation exception above; final transfer evaluation stays separate from development.

## Sources

- [Official 1B-IT SAE configuration at the checked revision](https://huggingface.co/google/gemma-scope-2-1b-it/blob/b0fa29457c3601df0a70c48a15534c738d7c10e0/resid_post/layer_13_width_16k_l0_medium/config.json)
- [SAELens pretrained registry](https://github.com/decoderesearch/SAELens/blob/main/sae_lens/pretrained_saes.yaml)
- [SAELens Gemma 3 loader and configuration conversion](https://github.com/decoderesearch/SAELens/blob/main/sae_lens/loading/pretrained_sae_loaders.py)
- [Gemma 3 model card](https://ai.google.dev/gemma/docs/core/model_card_3)

Checked November 4, 2026. The model card's example release name and layer differ from the current registry. Use the registry entry and real checkpoint config above when choosing a compatible SAELens version.
