# Character n-gram fairness audit

## Verified conditions

The corrected v3 manifest is NFC and defines the model input as `NFC(text)[:64]`. The saved masks identify positions in that exact view. The baseline exporter and BharatDLM position output agree on record IDs, target positions, source metadata, and original target codepoints for all five mask seeds and three training seeds. Counts are 47,193 (202), 47,167 (303), 47,200 (404), 47,418 (505), and 47,175 (606) per mask; each mask covers 1,686 test records. The audit script rejects duplicate method-position rows and unmatched IDs.

N-gram fitting is restricted to corrected-manifest training rows. Development-only tuning selected `alpha=0.01` for all seven count model variants; that setting was not changed for test masks. At each target, the evaluator first replaces all masked positions with the sentinel. Prediction receives the corrupted character view and position. The held-out target is compared only after prediction, so the target character is not an input to the predictor.

The model view is truncated at the same 64-codepoint boundary. Left-only models use up to four codepoints to the left and predict from left context. Bidirectional order-5 combines left and right conditional counts using a unigram correction; it can use up to four visible adjacent codepoints on each side but backs off at a masked neighbor. BharatDLM attention can use any visible location inside the 64-codepoint view. This asymmetry gives the neural model a wider nonlocal context, while the n-gram model has a simpler local count estimator. The experiment is therefore a fair matched-position baseline comparison but not a context-matched ablation.

## Baseline results

Mean across all 15 saved training/mask cells:

| Method | Micro accuracy | Record-macro accuracy |
|---|---:|---:|
| Always space | 17.625% | 17.436% |
| Character unigram | 17.625% | 17.436% |
| Left 2-gram | 21.417% | 21.311% |
| Left 3-gram | 24.214% | 24.211% |
| Left 5-gram | 25.887% | 26.010% |
| Bidirectional 2-gram | 26.236% | 26.242% |
| Bidirectional 3-gram | 31.446% | 31.641% |
| Bidirectional 5-gram | 33.966% | 34.343% |
| BharatDLM baseline, first commit | 18.015% | 17.895% |

Always-space, majority-character, and unigram predictions coincide on these data because whitespace is the most frequent training character and wins the deterministic tie rule. The record-level and source-level detail is in `all-mask-analysis/all_cell_metrics.csv` and `source_metrics_by_cell.csv`.

## Task interpretation

These evaluations score masked-character reconstruction. A left-only n-gram provides a left-context conditional at each masked position; it is not a conventional document-level next-token benchmark because the visible right side and other masked locations are part of the fixed restoration task. Bidirectional n-grams explicitly use both sides. Accuracy and character F1 here refer to masked target characters. CER is computed after replacing masked positions and keeping visible characters unchanged. These results must not be mixed with autoregressive next-character perplexity or word-level generation metrics.

The n-gram reconstruction output is available for all five masks. The saved BharatDLM position tables contain correctness and probabilities, not the predicted character IDs/strings needed to reconstruct complete text. Therefore paired accuracy is available, while BharatDLM CER and qualitative reconstructed strings are not recoverable from the current outputs.

Across the five masks, the bidirectional 5-gram has 18.16% macro character F1 and 29.88% support-weighted character F1 on masked targets. Its mean CER after restoring masked positions is 33.01% micro and 33.09% record-macro; exact full-record restoration is 0/1,686 on each mask. These restoration metrics are baseline-only because BharatDLM decoded strings were not saved. For single-label character prediction, micro-F1 equals accuracy by definition.

The five n-gram runs took 152.14, 157.60, 163.94, 163.83, and 153.58 CPU wall seconds for masks 202, 303, 404, 505, and 606 (791.09 seconds summed). Mask 303's valid metrics come from the clean rerun; its earlier interrupted duplicate log is preserved separately.
