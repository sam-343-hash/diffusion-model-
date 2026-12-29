# BharatDLM corrected benchmark report

## Status and scope

This report supersedes the previous sentence-level split as the scientific result. The prior benchmark and its outputs remain preserved in the parent output directory, explicitly labeled preliminary. The corrected split addresses the source-line leakage and duplicate 64-character model inputs identified by independent audit.

The experiment completed on real PHINC and IndicCorpV2 Hindi text. This is masked-character reconstruction using a 0.14M-parameter character-level prototype; it is not a test of a full Hindi/Hinglish free-generation system and is not a reproduction of LLaDA, iLLaDA, or SEDD.

## Corrected data split

| Corpus | Train records | Dev records | Test records | Parent groups train/dev/test |
|---|---:|---:|---:|---|
| PHINC | 12,343 | 686 | 686 | 12,343 / 686 / 686 |
| IndicCorpV2 Hindi | 17,995 | 1,000 | 1,000 | 6,500 / 355 / 358 |
| Total | 30,338 | 1,686 | 1,686 |  |

The corrected 33,710-record manifest SHA-256 is `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`. Deterministic deduplication removed 23 repeated model views before assignment (18 PHINC and 5 IndicCorpV2). Each input is NFC-normalized and viewed as `NFC(text)[:64]`. Full texts, 64-character model views, and source groups are all unique to one split; both corpora occur in every split. The independent test contains 1,000 IndicCorpV2 and 686 PHINC records. See [data provenance](DATA_PROVENANCE.md), [corrected manifest](../data/group_modelview_v2_manifest.csv), and [final audit](FINAL_AUDIT.json).

## Training and dev selection

Three fresh models were independently trained for 3,000 steps with seeds 13, 21, and 42. All used batch size 8, hidden size 64, four attention heads, two layers, dropout 0.1, learning rate 0.0003, warmup 100, and sequence length 64. Every best checkpoint was step 3,000, chosen by dev loss; all checkpoint states bind the new manifest digest, split digests/counts, source-group split digests, preprocessing settings, and train-only vocabulary digest. The CPU runtimes, dev loss, and peak memory are documented in [environment](ENVIRONMENT.md).

Twelve dev configurations used thresholds 0.2/0.4/0.6/0.8 and budgets 1/2/4 with 24 balanced dev examples and three mask seeds. The frozen choice was threshold 0.4 and budget 1, under the prespecified rule to maximize mean macro accuracy across the six non-variant CGR methods and then prefer lower sequence evaluations and calls. Highest dev macro accuracy was 0.178377 (pooled micro 0.181249); all thresholds tied at budget 1, and threshold 0.4 used fewer sequence evaluations than threshold 0.2. See [grid CSV](DEV_GRID_CONFIGS.csv) and [selection record](DEV_SELECTION.json).

## Held-out results

Each checkpoint was tested on the same 1,686 test record IDs with the same mask seed (101). Across the three independent training seeds, the table reports the mean and sample SD across seeds. Macro accuracy is the unweighted average of per-record masked-character accuracy; micro accuracy pools correct masked characters across all scored positions.

| Method | Macro mean (seed SD) | Pooled micro mean (seed SD) | Network calls/item | Sequence evaluations/item |
|---|---:|---:|---:|---:|
| Baseline | 0.180120 (0.002534) | 0.181548 (0.002177) | 15.655 | 15.655 |
| CGR token stored | 0.180118 (0.002550) | 0.181548 (0.002196) | 31.305 | 31.305 |
| CGR word stored | 0.180167 (0.002522) | 0.181583 (0.002195) | 16.527 | 16.527 |
| CGR token entropy | 0.180114 (0.002545) | 0.181541 (0.002190) | 22.519 | 22.519 |
| CGR token probed | 0.180112 (0.002546) | 0.181541 (0.002191) | 46.964 | 104.823 |
| CGR word probed | 0.180167 (0.002522) | 0.181583 (0.002195) | 17.398 | 17.623 |
| CGR word probed joint | 0.180167 (0.002522) | 0.181583 (0.002195) | 17.398 | 17.398 |

CGR accuracy differences from baseline are extremely small. For CGR word probed minus baseline macro accuracy, paired test-record bootstrap estimates were +0.000092 (95% CI −0.000107 to +0.000290) for seed 13, −0.000018 (−0.000105 to +0.000056) for seed 21, and +0.000066 (−0.000080 to +0.000288) for seed 42. These bootstrap intervals quantify test-record variation conditional on each trained model; they do not capture training-seed variation. The seed SD is reported separately in the table. This result does not provide evidence of a reliable CGR improvement.

The controls are reported separately in `test_seed_aggregate.csv`. The forward-call-matched controls had zero call-count mismatches across 10,116 controls per model; 10,639 of 30,348 total control runs used idle padding. This matches forward calls only, not FLOPs or sequence evaluations. Per-item network calls, sequence evaluations, idle evaluations, and wall time are recorded. Random-remasking controls match remasked unit counts; word-length variation can change remasked character-position counts.

## Previous versus corrected result

For example, baseline macro accuracy averaged 0.183049 on the previous sentence split and 0.180120 on the corrected group split. These distinct splits are not pooled, and the difference is descriptive rather than a causal estimate. The earlier source-line and model-view overlap findings, plus complete separate method results, are documented in [previous-versus-corrected comparison](PREVIOUS_VS_CORRECTED.md) and `test_results/previous_vs_corrected_split.csv`.

## Limitations

- All runs used CPU; CUDA was unavailable and MPS was unavailable at runtime.
- The final benchmark used one shared mask seed due runtime. The pilot and dev grid used three.
- The prototype's masked-character accuracy is low (about 18%) and does not establish useful unconditional generation.
- The forward-call-matched control uses idle padding and is not compute-equivalent.
- H-B/variant-aware generation was not run because row-level source/split/license metadata for an eligible variant lexicon was not verified.
- IndicCorpV2 uses the earliest eligible text from the first Hindi shard and simple punctuation segmentation; representativeness and segmentation quality remain limited.
- PHINC contains English-dominant Roman text, so Roman script is not synonymous with Hinglish.

## Files and verification

Per-seed CSVs include item, position, summary, source summary, paired comparisons, confidence analysis, mask manifest, and call-matching audits. Ten safeguard tests passed, including group exclusivity, model-view collision rejection, checkpoint manifest binding, train-only vocabulary behavior, test-content isolation, and dev-only grid selection. The synthetic smoke test passed as a pipeline check only; it is not research evidence. See `logs/` for complete pilot, training, grid, smoke, test, and audit logs.
