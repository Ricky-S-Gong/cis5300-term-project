# Main experiment configuration

The main experiment routes from Gemma 3 1B IT to Gemma 3 4B IT. Raw-state and SAE probes use only 1B prompt representations before answer generation. Failure routing predicts 1B errors. Benefit routing estimates P(4B correct | 1B prompt representation) minus P(1B correct | the same representation). Both language models and the SAE remain frozen. This supersedes the original proposal's 4B-to-12B model pair and its 4B layer-17 configuration.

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

## Checks before the full model run

The configuration and matrix dimensions have been verified from upstream metadata and the safetensors header. Full model inference and numerical SAE validation have not yet run.

Before generating all labels, load the pinned small model and SAE and check that their model names, activation dimension, and hook agree. Assert encoder shape `(1152, 16384)` and decoder shape `(16384, 1152)`. On a small train-only batch, check finite activations and encoded features, observed L0, and reconstruction error against a mean-activation baseline. Compare hook outputs with hidden-state entry 14 and compare each prompt's selected activation between padded and unpadded execution. Record the installed Transformers and SAELens versions, exact 4B revision, precision, and GPU alongside the cache. The SAE/model checkpoint metadata match has passed; these numerical checks remain required before treating extracted features as validated.

GSM8K and SVAMP records and split memberships are shared across the model-pair change. Failure labels will be generated anew for the selected models. Tune probes and routing thresholds on train/dev, then evaluate once on the untouched official GSM8K test and SVAMP transfer sets.

## Sources

- [Official 1B-IT SAE configuration at the checked revision](https://huggingface.co/google/gemma-scope-2-1b-it/blob/b0fa29457c3601df0a70c48a15534c738d7c10e0/resid_post/layer_13_width_16k_l0_medium/config.json)
- [SAELens pretrained registry](https://github.com/decoderesearch/SAELens/blob/main/sae_lens/pretrained_saes.yaml)
- [SAELens Gemma 3 loader and configuration conversion](https://github.com/decoderesearch/SAELens/blob/main/sae_lens/loading/pretrained_sae_loaders.py)
- [Gemma 3 model card](https://ai.google.dev/gemma/docs/core/model_card_3)

Checked November 4, 2026. The model card's example release name and layer differ from the current registry. Use the registry entry and real checkpoint config above when choosing a compatible SAELens version.
