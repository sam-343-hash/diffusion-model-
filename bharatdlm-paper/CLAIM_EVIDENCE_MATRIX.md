# Claim–evidence matrix

| Paper claim | Evidence inspected | Status / qualification |
|---|---|---|
| Model is a small character-level masked reconstruction model (~0.14M parameters), not a pretrained large diffusion LM | `outputs/v3_mask_robustness/tiny_dlmver2.py`; v2/v3 protocol and audit reports | Supported; task is masked-character reconstruction, not open-ended generation |
| Corrected split contains 30,338 train, 1,686 dev, 1,686 test; PHINC 13,715 and IndicCorpV2 19,995 retained records | Corrected v2/v3 manifests; provenance and validation reports | Supported; manifest SHA-256 `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77` |
| 18 PHINC and 5 IndicCorpV2 rows removed at model-view deduplication | Corrected manifest and dataset provenance report | Supported; explicitly identified as post-preparation deduplication |
| Hindi example is a real non-test IndicCorpV2 training record | Corrected manifest entry `indiccorp:hi-1.txt:10001:0` | Supported; text and source group checked; gloss/transliteration should receive author review |
| V3 has 15 seed-by-mask cells and reuses the v2 held-out records and frozen checkpoints | V3 final report, completion validation, checkpoint bindings | Supported; v3 is post-hoc exploratory, not an independent test set |
| Baseline v3 macro accuracy ~0.178951; pooled micro ~0.180152; six CGR mean paired macro differences are small and negative | Final v3 aggregate CSV/report and independent recomputation | Supported; no demonstrated improvement |
| All six source-group cluster-bootstrap macro intervals include zero | `SOURCE_GROUP_BOOTSTRAP_REPORT.md`, `source_group_bootstrap_results.csv`, `record_vs_cluster_bootstrap.csv` | Supported; 10,000 corpus-stratified replicates, fixed seed 8,675,309; conditional on observed training/masking seeds |
| Bootstrap structure: 1,686 records, 1,044 clusters; IndicCorpV2 1,000 records/358 groups, PHINC 686 singleton groups | Source-group bootstrap report and corrected manifest | Supported; one IndicCorpV2 group has 71 records; repeated cell differences are averaged within record before cluster resampling |
| Confidence discrimination is weak in this reconstruction setup | Saved confidence analyses; AUROC near 0.5 | Supported narrowly; AUROC does not establish calibration or general confidence quality |
| Word-level methods have the same remasked positions and first-commit correctness in saved comparisons | Method trace diagnostics | Supported for observed metrics; exact decoded output equality is unverified because generated token IDs were not retained |
| Controls: sequence-evaluation-matched MC dropout; forward-call-matched idle diagnostic; random-remasking controls | Protocol, run logs, validation | Supported; FLOPs were not measured, so no full compute-match claim |
| v2 versus v3 differences | v2/v3 saved aggregate outputs | Descriptive comparison only; same test records/checkpoints, repeated masks are not independent test sets |
| Per-seed variability | V3 final report and all-cell aggregates | Training-seed and masking-seed SDs are reported separately and descriptively; neither is a confidence interval |
