# Independent implementation audit (foundation milestone)

Audited source: `../v3_mask_robustness/tiny_dlmver2.py`, v2 counterpart, saved cell results, corrected manifest, and `../research_audit/CODEX_AUDIT_REPORT.md`. This is a code and artifact audit; no model was retrained.

## Confirmed implementation bugs

- **Confidence metric naming is inconsistent.** The production `confidence_analysis()` computes the field named `auroc` from `first_probability`; the independent recomputation computes AUROC from `first_entropy_confidence`. Both are valid ranking scores with larger values intended to indicate greater confidence, but they are different metrics and the unqualified name hides that distinction. New outputs explicitly name each score.

## Scientific design limitations

- The model uses a fixed 64-codepoint view. This removes right-side context after the cutoff and can split grapheme clusters. It is a constrained character reconstruction task, not general-purpose language modeling.
- The frozen vocabulary/model class set is derived from training views, but must be audited against the exact encoded views and checkpoint before changing context length. New context configurations require separately trained checkpoints.
- Argmax generation is deterministic conditional on the masked input. Remasking can revisit positions, but cannot sample alternative candidate tokens; this limits the interpretation of remasking as uncertainty-driven exploration.
- The current weighted corruption loss is a denoising surrogate. Its batch reduction divides the sum of per-position weighted cross-entropy by the batch's maskable-character count. A likelihood-bound claim needs a separate derivation of the corruption-time distribution and weighting; the source itself disclaims perplexity comparability.
- Existing training budgets and the tiny parameter count are not evidence of convergence or sufficient capacity. A controlled step/budget study is still needed.

## Evaluation limitations

- Saved position rows contain correctness/probability summaries, not exact decoded strings. CER/WER/exact reconstruction cannot be reconstructed faithfully from these rows.
- Network calls and sequence evaluations are counters, not FLOPs. The idle-forward control is a diagnostic, not equal total computation.
- Repeated mask seeds reuse the same held-out records. V3 is post-hoc exploratory and does not create independent test sets.
- Calibration/Brier calculations here use the first-pass top-1 probability as a forecast of the binary event “first committed character is correct.” This is a defined proxy target, not a full multiclass Brier score over saved class probabilities.

## Possible improvements

- Compare codepoint and grapheme/akshara tokenization, several context lengths, and vocabulary derived after view construction.
- Persist exact reconstructed strings and class probabilities for outputs that claim edit-distance or multiclass calibration metrics.
- Add train-only character n-gram and stronger learned baselines under common fixed masks; report source- and record-weighted estimates separately.
- Factor training objective, data, model and decoder behind registered interfaces and capture a per-run immutable configuration.

## Unverified hypotheses

- Longer contexts may improve reconstruction; no controlled length experiment was run.
- N-gram baselines may be competitive; this milestone's results are one mask-seed evaluation and not an inferential comparison.
- Current training may be underfit; no convergence or budget sweep was run.
