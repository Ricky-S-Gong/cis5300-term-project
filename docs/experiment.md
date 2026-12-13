# Model and data setup

We use Gemma 3 1B IT to answer math questions and Gemma 3 4B IT when the router
predicts a likely failure. The probes read the 1B model's prompt activations
before it generates an answer.

GSM8K supplies 6,726 training questions, 747 development questions, and the
official 1,319-question test set. SVAMP supplies 1,000 transfer questions. We
fit probes on train and choose thresholds on dev. The SVAMP run uses the same
thresholds. [Data and split details](../milestones/milestone1/data.md)

## Prompt and scoring

We pass the following message through each model's own chat template.

```text
Solve the problem step by step. End with Final answer: <number>.

{question}
```

We decode greedily for up to 2,048 new tokens. The
[answer parser](../src/data/relabel.py) extracts the final number and compares
it with the reference. Wrong and unparseable answers count as failures.
Parsing failures and truncation are recorded separately.

## Prompt features

| Setting | Value |
| --- | --- |
| Small model | `google/gemma-3-1b-it` |
| Larger model | `google/gemma-3-4b-it` |
| SAE repository | `google/gemma-scope-2-1b-it` |
| SAE directory | `resid_post/layer_13_width_16k_l0_medium` |
| Layer | Decoder block 13, zero-indexed |
| Input and SAE feature sizes | 1,152 and 16,384 |
| SAE activation | JumpReLU |

We take the last valid prompt token or use up to the last 32 prompt tokens,
depending on the probe. The attention mask determines which positions are
valid. The raw probe reads the residual stream. The SAE probe encodes those
same residuals before pooling or passing them to the sequence model.

[The probing setup](../milestones/milestone3/README.md) explains how to get
the inputs and train the probes. The exact model and SAE revisions are in
[the feature preparation script](../milestones/milestone3/prepare.py).
The [routing lock](../milestones/milestone4/routing/examples/routing-lock.json)
records the models, decoding settings, and development thresholds used for
routing.
