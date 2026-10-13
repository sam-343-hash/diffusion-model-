# BharatDLM paper finalization inventory

Inspected 2026-10-13 in the project workspace. Historical research code, checkpoints, raw outputs, reports, and paper versions are preserved.

## Authoritative paper source and history

- Latest conversation PDF attachment `BharatDLM_research_paper_final (1).pdf`, SHA-256 `edd4333390ac51b9a4cb48cf7331f48bce44da985f989458e0cb7ba1d1b3045c`.
- Its matching source is `outputs/research_audit/final_paper_final/main.tex`; its matching bibliography is `outputs/research_audit/final_paper_final/references.bib`. The PDF is byte-identical to the latest conversation PDF.
- `outputs/research_audit/final_paper/` contains the older manuscript/PDF version and supporting audit documents; it is retained as history and was not selected as authoritative.
- `outputs/research_audit/final_paper_final/` contains the prior corrected source package, ACL style/bibliography files, Noto Sans Devanagari font and OFL, README, build script, PDF, and validation notes.
- The older supplied `document.zip` contains only `document.tex`; it is preserved and is not the authoritative current source package.

## Research evidence located

- Audit sources: `outputs/research_audit/CODEX_AUDIT_REPORT.md`, `METHOD_TRACE_DIAGNOSTICS.md/.json`, `RESULTS_RECOMPUTATION.md/.csv/.json`, `ARTIFACT_PACKAGE_AUDIT.md`, `SOURCE_GROUP_BOOTSTRAP_REPORT.md`, `source_group_bootstrap_results.csv`, and `record_vs_cluster_bootstrap.csv`.
- v2 evidence: `outputs/v2/reports/FINAL_BENCHMARK_REPORT.md`, protocol, provenance, checkpoint bindings, and `outputs/v2/data/group_modelview_v2_manifest.csv`.
- v3 evidence: `outputs/v3_mask_robustness/FINAL_BENCHMARK_REPORT.md`, `reports/FINAL_RESULTS_VALIDATION.json`, `reports/ARTIFACT_SHA256.json`, `reports/ENVIRONMENT.json`, corrected manifest, result CSVs, and executed `tiny_dlmver2.py`.
- v3 has 15 validated train-seed × mask-seed cells, using three frozen checkpoints and the same 1,686 test records as v2. It is explicitly post-hoc/exploratory.
- The corrected manifest SHA-256 verified directly as `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`.
- Source-group bootstrap and comparison tables are present. No new training or benchmark evaluation is required for this paper finalization.

## Build and references located

- Official *ACL style and bibliography files, Noto Sans Devanagari TTF/OFL, relative-font XeLaTeX source, and a Tectonic build script are present in `final_paper_final/`.
- The manuscript references eight works/resources in `references.bib`; each publication reference was checked against its official NeurIPS page, ACL Anthology record, or publisher dataset card. Dataset-card records have no established publication date and will be represented as undated, with access date stated.
- The manuscript has no external figure/table files and no `\\input`, `\\include`, or `\\includegraphics` dependencies.
- Current NAACL 2027 and *ACL format/review instructions were checked against official pages on 2026-10-13. The draft is an anonymized review version.

## Scope of the new version

The final deliverables will be written to this separate directory. Planned corrections are limited to the printed manifest digest, accurate undated dataset-card bibliography entries, fuller saved-data results reporting, and current reproducibility/compliance documentation. No results, claims, model code, checkpoints, or historical outputs will be changed.
