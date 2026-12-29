> **Preliminary and superseded:** this report describes the prior sentence-level split. Independent audit found IndicCorpV2 source-line groups across splits and duplicate 64-character model inputs. Do not treat these results as the final leakage-controlled benchmark. The corrected rerun and separate comparison are in [outputs/v2/reports/FINAL_BENCHMARK_REPORT.md](../v2/reports/FINAL_BENCHMARK_REPORT.md).

# BharatDLM: benchmark report

## Status

The manifest-aware workflow, safeguards, real-data pilot, three independent training runs, dev-only grid, and full held-out test benchmark completed. Results below are actual outputs. The model is a small character-level prototype and results are limited to masked-character reconstruction on these corpora; they do not establish general Hindi/Hinglish generation quality or transfer to large subword DLMs.

## Data and splits

| Corpus | License documented by source | Train | Dev | Test | Total |
|---|---|---:|---:|---:|---:|
| PHINC `Sentence` only | CC BY 4.0 | 12,359 | 686 | 688 | 13,733 |
| IndicCorpV2 Hindi | CC0 (card statement for project-created data) | 18,000 | 1,000 | 1,000 | 20,000 |
| Total |  | 30,359 | 1,686 | 1,688 | 33,733 |

PHINC had 13,738 observed rows; 3 short rows and 2 exact normalized duplicates were dropped. IndicCorpV2 had 20,264 segments examined; 184 short, 9 without Devanagari, and 71 duplicates were dropped before retaining 20,000 unique Hindi segments. The manifest audit found no empty or non-NFC text, duplicate IDs, normalized duplicate text within/across sources, or train/dev/test overlap. Detailed provenance, caveats, source citations, and SHA-256 digests are in `DATA_PROVENANCE.md`, `ARTIFACT_AUDIT.md`, and `data/preparation_metadata.json`.

## Procedure actually run

Three fresh models (training seeds 13, 21, 42) trained for 3,000 steps, batch size 8, 0.14M parameters, sequence length 64, CPU only. Each best checkpoint was selected on dev; all best steps were 3,000. A 12-configuration threshold/budget grid ran on 24 balanced dev items and three mask seeds. Every grid choice had the same mean masked-character accuracy (0.1775503); threshold 0.4 / budget 4 was selected by a dev-only cost tie-break of fewer sequence evaluations, then calls, then remasked positions. Full test used all 1,688 items per model with the frozen setting, 16 denoising steps, one remask cap, one extra pass, and shared mask seed 101. This single final mask seed is a CPU runtime limitation; independent training-seed variation and item bootstrap intervals are both reported separately.

The benchmark compared baseline and six non-variant CGR methods, each with random-remasking and forward-call-matched controls with idle padding. There are 32,072 item-method rows per training seed (19 method/control rows per item) and 904,058 position rows per seed. Hook verification passed for all runs. Every forward-call-matched control had zero call mismatch; across the three runs 10,319 of 30,384 controls used idle padding. Idle padding matches calls, not FLOPs or sequence evaluations. The random-remasking controls matched remasking unit counts; character-position totals can differ for word-level controls because randomly selected words have different lengths.

## Held-out results

Mean masked-character accuracy across the three training seeds, with sample standard deviation across training seeds:

| Method | Test accuracy | Seed SD | Mean network calls/item | Mean sequence evaluations/item |
|---|---:|---:|---:|---:|
| Baseline | 0.183049 | 0.001466 | 15.664 | 15.664 |
| CGR token stored | 0.183049 | 0.001466 | 31.321 | 31.321 |
| CGR word stored | 0.183069 | 0.001467 | 16.290 | 16.290 |
| CGR token entropy | 0.183049 | 0.001466 | 21.885 | 21.885 |
| CGR token probed | 0.183049 | 0.001466 | 46.995 | 58.397 |
| CGR word probed | 0.183085 | 0.001480 | 16.927 | 17.090 |
| CGR word probed joint | 0.183085 | 0.001480 | 16.927 | 16.927 |

Paired, item-bootstrap difference for CGR word probed vs baseline was +0.0000928 (95% CI +0.0000165 to +0.0001947) for seed 13, +0.0000551 (CI -0.0000769 to +0.0002085) for seed 21, and -0.0000402 (CI -0.0001032 to 0.0000000) for seed 42. These are tiny effects and do not show a consistent benefit across independently trained models. Other token-level CGR methods matched baseline accuracy to the reported precision while using more network calls. Word-level remasking had a small, inconsistent character-accuracy change. Empty confidence bins remain N/A and unpaired network-call differences are undefined for baseline/direct CGR rows; the metric audit is in `METRIC_AUDIT.md`. Full per-seed comparisons with 2,000 paired bootstrap resamples are in `test_results/test_seed*_comparisons.csv`; source-stratified paired comparisons are in `test_results/test_source_comparisons.csv`.

Across sources, baseline accuracy averaged 0.178458 (seed SD 0.000468) on PHINC and 0.186208 (seed SD 0.002154) on IndicCorpV2. The Roman-script group is not synonymous with Hinglish; report source groups rather than interpreting script heuristics as language labels. Confidence AUROC was about 0.539 on the held-out masked positions, only slightly above chance. Word-level stored/probed variants reduced some word-quality proxy errors in some seeds, but effects were small and not consistent enough to support H-C. No spelling-variant result exists.

## Interpretation and limitations

This is a weak character-level model: overall masked-character accuracy is about 18%, and the unconditional pilot sampler emitted whitespace-only output. CGR's test accuracy gains are negligible in magnitude and inconsistent across training seeds. The results do not support a strong claim that confidence-guided remasking improves Hindi/Hinglish generation. They are most useful as a negative/low-effect result for this prototype and evaluation setup.

The final run used one mask seed (101), though the diagnostic pilot and dev grid used three. Confidence intervals resample test records and do not replace independent training-seed variability. The forward-call-matched control is not sequence-evaluation or FLOP matched. Aksharantar row-level source/split/license metadata was not verified and no eligible train-only variant lexicon was built, so the variant-aware method/H-B was not run. PHINC is noisy social-media text; the IndicCorpV2 subset is the earliest eligible unique text in the first Hindi shard and can be source-order biased. Sentence segmentation was a transparent punctuation/line heuristic.

## Completion checklist

- [x] Real PHINC and IndicCorpV2 data acquired; provenance and licenses documented
- [x] Frozen 90/5/5 source-stratified split audited; no exact normalized text leakage
- [x] Manifest-aware trainer/checkpoint/test workflow implemented; six safeguard tests pass
- [x] Synthetic smoke and forward-hook compute-matching checks pass (software-only)
- [x] Pilot trained and evaluated on a balanced held-out test subset
- [x] Models independently trained with seeds 13, 21, and 42
- [x] Baseline, six applicable non-variant CGR methods, random-remasking and call-matched controls run on full test
- [x] Per-item, per-position, summary, paired comparison, confidence, step, mask, compute, source, and seed aggregate CSVs saved
- [ ] Variant-aware H-B run (Aksharantar row-level metadata not verified; method omitted)
