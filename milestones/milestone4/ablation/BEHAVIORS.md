# Gemma 3 1B behavior ablation

## Annotation protocol

See [review-prompts.yaml](review-prompts.yaml) for the discovery review and
labeling templates reconstructed from the archived protocol.

Read the question packet first. For each question and each behavior, record
`"question-id/C": {"eligible": true, "evidence": "expected operation"}` in
`SPLIT-opportunities.json`. Use the same structure for A and B. Ineligible
entries may use empty evidence. One question can qualify for multiple behaviors.

| Behavior | Eligibility | Error evidence |
| --- | --- | --- |
| C, omitted per-unit multiplier | The requested result requires a count multiplied by its associated per-unit quantity. | Quote where the solution substitutes the count for the resulting total. For train 01091, the solution uses 240 days as 240 bottles, omitting 0.5 bottle/day. |
| A, missing subtotal | The requested result combines two or more distinct additive or subtractive amounts. | Quote a necessary amount already established in the solution and the aggregation where it is missing. For train 04590, the last calculation uses this week's 480 and drops last week's 240. |
| B, wrong reference | A comparative relation has an identifiable entity, attribute or time as its reference. | Quote the relation and identify the substituted reference. For train 02815, the solution substitutes Nora's age in ten years for her current age. |

Score answer packets in their shuffled order with condition and feature ID hidden.
Save `SPLIT-labels.json` keyed by the packet's opaque IDs. Each value has
`error` (true, false or null) and `evidence` (the actual step or why it cannot
be judged). Score the final reasoning path, including a self-correction if the
solution explicitly abandons an earlier step. Judge the step independently of
numeric answer correctness. A present multiplier with incorrect arithmetic is
an arithmetic error. A bare wrong result or an incomplete relevant step is
unjudgeable. Flag apparent dataset-answer conflicts in the evidence. Keep the
archived parser outcome as the accuracy metric and retain those rows for audit.

For dev and test, a second reviewer receives only the review packet and question
packet. Save their labels in `SPLIT-review-labels.json`. Resolve every differing
label in `SPLIT-adjudicated.json` using the same format, with an empty JSON
object if there are no differences. Preserve the primary and review files.

## Run

From the experiment directory on Spruce, use the existing M3 Python environment
with `behaviors.py PHASE SPLIT --out "$PWD/behavior-study"`. Keep an independent
output directory for this experiment. The runner checks input hashes and
persists results per question and condition.

1. Run `train-activation train` on one available A100 to cache the activation
   bitmap independently of labels. Run `questions train`, annotate opportunities,
   run `answers train`, and annotate the answer packet. Run `select train` to
   reuse the bitmap and lock the behavior-specific candidates.
2. Run `questions dev` and annotate opportunities. Run `scan dev` to count
   activation and import compatible cached outputs. Run `pilot dev` on one
   A100. Verify the 32-question pilot log before scheduling the remaining jobs.
3. Run `schedule dev --workers N` with up to five available A100s. Run one
   `generate dev --workers N --worker INDEX` per selected card using
   `CUDA_VISIBLE_DEVICES` and distinct zero-based indexes. Resume by rebuilding
   the schedule after stopped workers have exited. Run under tmux and keep the
   logs. Use pilot generation seconds and queued token estimates for the ETA.
4. Run `answers dev`, annotate answers, run `review dev`, complete review and
   adjudication, and run `report dev` followed by `lock dev`.
5. Follow the dev steps for test, with the existing dev pilot and lock. The
   output includes per-question pairs, an unfiltered view and a view excluding
   the disclosed examples, paired intervals and exact sign tests. Report the
   exploratory test result for 801 on C first, then A and B and the joint C
   comparison. Paste verified counts and worked examples into M4 Slides.

The protocol targets at most four unique features and one joint intervention.
Inactive single conditions share the complete reconstruction. A two-feature
condition shares the matching single-condition output when exactly one feature
fires. Complete SAE reconstruction is generated for eligible questions and
all questions with a selected feature active, so unchanged paired accuracy
outside that union contributes zero.
