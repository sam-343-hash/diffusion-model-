# Build and validation report

## Source and evidence

The active source is `main.tex`, recovered from the audited project source `outputs/research_audit/final_paper_final/` and updated in this versioned directory. The manuscript PDF supplied by the author was compared against the earlier corrected package; its SHA-256 was `edd4333390ac51b9a4cb48cf7331f48bce44da985f989458e0cb7ba1d1b3045c`. This package intentionally differs because it corrects the printed split-manifest digest, updates dataset-card access metadata, and adds audited aggregate, source-stratified, confidence, seed-variability, v2/v3, and source-group bootstrap results. No benchmark was rerun and no original project artifact was overwritten.

The corrected split manifest SHA-256 is `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`. The paper's results and methodological statements are mapped to their evidence in `CLAIM_EVIDENCE_MATRIX.md`.

## Build

Build command from this directory: `./build_paper.sh`. The package requires Tectonic 0.17.0 (XeTeX) available on `PATH`; bibliography processing is handled by Tectonic. The PDF has 7 A4 pages. Main content occupies at most 7 pages, within the current NAACL long-paper review limit of 8 pages excluding references. The bibliography has 8 entries and citations resolve. The final source build log has no TeX errors, undefined citations/references, or overfull boxes. An upstream `lineno.sty` invalid-UTF-8 warning and underfull-box warnings remain disclosed; the official style files were not modified.

## PDF inspection

All 7 pages were rendered at 120 dpi and visually inspected. The paper has two-column ACL review layout, review line and page numbers, anonymized author block, equations, tables, limitations, ethics statement, and references. The genuine Unicode Devanagari example is from the corrected training split and visually renders vowel signs, conjuncts, danda punctuation, and line wrapping. All PDF fonts are embedded, including Noto Sans Devanagari Regular. Text extraction may reorder pre-base vowel signs; the rendered page was checked visually.

## Clean-extraction package check

The archive `BharatDLM_research_paper_source.zip` passed `unzip -t` with no errors. It was extracted into a fresh `/tmp/bharatdlm_clean_extract_20261013` directory and rebuilt using `./build_paper.sh` with Tectonic 0.17.0 on `PATH`; the clean build exited successfully and used only the extracted source package plus the installed Tectonic distribution/cache. Both PDFs have 7 pages and their extracted page text is identical. Rendering both PDFs at 120 dpi produced pixel-identical images on all 7 pages. The source PDF SHA-256 is `2006251535b7d07e7eb1589db46f3ea509f5057af99a913c6d11deaa4b8e2178`; the clean rebuild has a different byte hash because PDF creation metadata changes. The TeX source contains no machine-specific absolute paths. The ZIP contains only relative archive paths and includes the PDF, LaTeX source, bibliography, official style files, licensed font, build script, and audit documents.
