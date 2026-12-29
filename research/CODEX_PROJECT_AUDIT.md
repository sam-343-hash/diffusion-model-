# BharatDLM project audit

## Scope and evidence

Reviewed the actual v3 source `bharatdlm-reproducibility/project/outputs/v3_mask_robustness/tiny_dlmver2.py`, the v2 source, saved 15-cell v3 position outputs, corrected split manifest, and `research_audit/audit_recompute.py`. Line references below are from the v3 source at audited commit `80b5f775a57ea4356dc2dcbd54cec942d6cc3f53`.

## Architecture and pipeline

- `TinyDLM` has a character-ID embedding, learned absolute positions, a four-layer pre-norm Transformer encoder (default hidden 256, four heads, FFN 1024), final layer norm and vocabulary projection (lines 383–415). It is a bidirectional masked reconstructor; no causal attention mask is used.
- Training corrupts each row with a sampled row-level rate on `[min_rate,1]`, masks eligible non-PAD/non-UNK tokens, forces a mask for empty draws, and predicts only masked targets (418–447). `MASK_ID` is excluded from targets. The tests should cover PAD/UNK-only rows and forced-mask fallback when torch is available.
- The current estimator weights each masked-token CE by `1/rate`, sums across rows and positions, then divides by the batch count of maskable positions (440–445, 583). It is a Monte Carlo denoising surrogate under the implemented corruption law. The implementation/report disclaims published-comparable perplexity. It is **not established here** as an exact ELBO; no bug is claimed absent a derivation of the intended target objective.
- AdamW and a warmup/decay LambdaLR are used (training block 570 onward); best checkpoint selection is by validation weighted loss (575 onward). The 64-position cap is fixed by `ModelConfig.seq_len` (386) and used by view construction. Longer context is a separate model/vocabulary/checkpoint experiment.
- Prediction applies softmax to model logits after masking special output IDs; `first_probability` is the maximum allowed token probability. `first_entropy_confidence` is `clip(1-H(p)/log(V),0,1)` (709–714). Confidence-based policies use these same score families in the sampler.

## Classified findings

| Finding | Classification | Evidence / limit |
|---|---|---|
| Unqualified AUROC uses top-1 probability in production, entropy confidence in independent recomputation | Evaluation issue | `confidence_analysis()` lines 1446–1474 uses `first_probability`; audit recomputation lines 232–265 reads `first_entropy_confidence`. Both label `first_correct` positive. |
| 64 codepoint view loses later context and can split combining sequences | Scientific limitation | Fixed `seq_len=64`; not a runtime defect. No longer-context experiment has run. |
| Vocabulary may include symbols absent from views | Unverified hypothesis | Must compare exact checkpoint symbol list to encoded training view counts. Not inferred from pre-truncation source text alone. |
| Length-dependent normalization changes example contribution | Scientific limitation | Global masked-character denominator means longer views contribute more total positions; it is not per-sequence normalized. Whether that is undesirable depends on the estimand. |
| Training may be insufficient | Unverified hypothesis | Checkpoints and step logs exist, but no matched training-budget convergence study is run here. |
| Deterministic argmax plus extra remasking may spend calls without correcting errors | Possible improvement | Code is deterministic at decode given the same mask and model. Saved results can measure flips/calls; it is not proof that the policy is always wasteful. |
| Saved evaluation lacks exact BharatDLM output strings | Evaluation issue | Position CSV stores correctness/probabilities/remask fields, not predicted IDs or decoded strings. CER/WER and exact reconstruction cannot be reconstructed. |
| “Matched compute” labels could overstate matching | Evaluation issue | Network calls and sequence evaluations are not FLOPs. Keep forward-call idle diagnostics distinct from total computation. |
| Existing test evidence has been inspected repeatedly | Scientific limitation | V2 and v3 results are exploratory; repeated mask seeds reuse the same test records. |

## Unicode and data handling

The baseline view implementation uses Python Unicode codepoint slicing, not grapheme segmentation. A codepoint is not necessarily a visible grapheme or linguistically valid Devanagari akshara. NFC/grapheme/akshara representations need separately frozen data views, vocabularies and models. The corrected manifest hash is `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`.

## Environment constraint

Current host is ARM64 Apple hardware, Python 3.14.6, with 21 GiB free when checked. The active interpreter has no PyTorch, so checkpoint execution, CUDA/MPS availability through PyTorch, neural-model retraining and context/objective ablations were not run in this milestone.
