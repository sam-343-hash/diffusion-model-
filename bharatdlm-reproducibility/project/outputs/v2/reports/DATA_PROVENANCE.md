# Data provenance: corrected group and model-view split

Acquisition metadata and original source details are preserved from the prior run. The current corrected manifest is `data/group_modelview_v2_manifest.csv`, SHA-256 `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`.

## PHINC

Source: [LingoIITGN/PHINC](https://huggingface.co/datasets/LingoIITGN/PHINC), direct `PHINC.csv` file. The Hub card reports 13,738 sentence pairs and CC BY 4.0. The paired English translation was not used. Attribution: Srivastava and Singh (2020), [PHINC: A Parallel Hinglish Social Media Code-Mixed Corpus for Machine Translation](https://aclanthology.org/2020.wnut-1.7/). CC BY 4.0 attribution is required.

Observed rows: 13,738. The initial preparation excluded 3 rows shorter than 8 Unicode code points and 2 exact normalized duplicates, leaving 13,733. The corrected model-view deduplication removed 18 more PHINC records; retained: 13,715. Text is stripped and NFC-normalized. Each retained PHINC record is its own source group because no documented document-group key was available. PHINC is user-generated social-media text and contains English-dominant Roman examples; Roman script is not a reliable Hinglish label.

## IndicCorpV2 Hindi

Source: [AI4Bharat IndicCorpV2](https://huggingface.co/datasets/ai4bharat/IndicCorpV2), configuration `indiccorp_v2`; Hindi files include `data/hi-1.txt`, `data/hi-2.txt`, and `data/hi-3.txt`. Each is approximately 26.7 GB. The initial preparation streamed the first Hindi shard and stopped after 20,000 retained unique Hindi segments; it did not download the full shard. The Hub card states that data created as part of the work are CC0 and associates the corpus with the ACL 2023 paper. Citation: Doddapaneni et al. (2023), [Towards Leaving No Indic Language Behind](https://aclanthology.org/2023.acl-long.693/).

The initial 20,000 eligible records came from 20,264 segments examined. The initial exclusions were 184 short segments, 9 without Devanagari, and 71 exact duplicates. Five additional records were removed because their NFC-normalized first 64 Unicode code points duplicated another model input. Corrected retained count: 19,995. Segments were created using danda, `!`, `?`, and source line boundaries; this is a transparent heuristic, not a linguistically validated segmenter. Sampling remains the earliest eligible unique content in the first Hindi shard and may be source-order biased.

## Corrected split and deduplication

Before split assignment, records are sorted by `(source_corpus, row_id)` and deduplicated on `NFC(text)[:64]`, preserving the first stable record ID. All 23 removals are enumerated in `data/model_view_dedup_audit.csv`. Whole-text uniqueness is audited separately. IndicCorpV2 parent groups are parsed strictly from `indiccorp:<filename>:<original_line_number>:<segment_number>` and use filename plus original line number. Malformed IDs fail preparation. PHINC parent groups use the individual row ID.

Groups are randomized with seed 20261011, ordered largest-first, then assigned indivisibly to the split with the lowest current fraction of its target record count (90/5/5). This keeps both sources represented while accepting group-size rounding. Exact counts and parent-group counts are in `data/corrected_split_counts.csv`; the full split configuration and manifest digest are in `data/group_split_summary.json`.

| Source | Train records / groups | Dev records / groups | Test records / groups | Total records |
|---|---:|---:|---:|---:|
| PHINC | 12,343 / 12,343 | 686 / 686 | 686 / 686 | 13,715 |
| IndicCorpV2 Hindi | 17,995 / 6,500 | 1,000 / 355 | 1,000 / 358 | 19,995 |
| Total | 30,338 | 1,686 | 1,686 | 33,710 |

Validation finds no cross-split duplicate full texts, 64-character model views, or parent groups. Each source appears in train, dev, and test. Audit counts are in `reports/FINAL_AUDIT.json`.

## Earlier split

The earlier 33,733-record sentence-level split is retained in the parent output directory and identified as preliminary/superseded. It is not blended into corrected results. The independent audit documented 1,232 IndicCorpV2 source lines spanning splits and 8 model-view prefixes crossing split boundaries. See `reports/PREVIOUS_VS_CORRECTED.md` for a separate descriptive comparison.
