# BharatDLM research paper source package

This package contains an anonymized ACL review-format paper, its bibliography and build dependencies, the corrected PDF, and validation notes. It is a paper-source package; the large benchmark archives remain separately preserved in the project.

## Rebuild prerequisites

- Tectonic 0.17.0 or compatible newer release. The paper uses Tectonic's XeTeX engine and automatically runs the required bibliography and reference passes.
- Internet access on the first build so Tectonic can fetch the TeX bundle. Later builds can use Tectonic's local bundle cache.
- No system Devanagari font installation is needed: the package includes Noto Sans Devanagari v2.007 obtained from the Noto/Google Fonts distribution with its SIL Open Font License in `assets/OFL.txt`. The font is selected through a relative path in `main.tex`; it was not copied from a system font directory.

Install Tectonic using your platform's package manager or the official Tectonic release instructions. On macOS with Homebrew:

```sh
brew install tectonic
```

## Build

From this directory, run:

```sh
./build_paper.sh
```

The script runs `tectonic --version`, then:

```sh
tectonic main.tex -o build --keep-logs --keep-intermediates
```

It copies the resulting `build/main.pdf` to `BharatDLM_research_paper_final.pdf`. To build manually, run the same Tectonic command and copy the PDF yourself. Paths in the source and build script are relative to this directory.

## Package contents

- `main.tex`: corrected manuscript source based on the sole file in the supplied `document.zip`.
- `references.bib`: all cited bibliography entries.
- `acl.sty` and `acl_natbib.bst`: unmodified official *ACL style and bibliography files, with provenance recorded in `STYLE_FILES_SOURCE.md`.
- `assets/NotoSansDevanagari.ttf` and `assets/OFL.txt`: bundled Devanagari font and license.
- `BharatDLM_research_paper_final.pdf`: compiled review-format paper.
- `BUILD_AND_VALIDATION_REPORT.md`, `AUTHOR_ACTION_ITEMS.md`, `SOURCE_CHANGELOG.md`, `STYLE_FILES_SOURCE.md`, and `SHA256SUMS.txt`.

No figures, external tables, or other `\input`, `\include`, or `\includegraphics` files are referenced by `main.tex`. The source uses the relative bibliography name `references` and the relative font directory `assets/`.

## Evidence and scope

The quoted Hindi record is verified in the corrected split manifest as IndicCorpV2 training record `indiccorp:hi-1.txt:10001:0`; its text, source group, and train split are retained in the manifest. The paper reports the benchmark and audit results without rerunning the benchmark. V3 remains a post-hoc exploratory extension on the same held-out records.

The complete source package is also provided as `BharatDLM_research_paper_source.zip`. Verify it with `unzip -t BharatDLM_research_paper_source.zip` and compare the PDF/source hashes against `SHA256SUMS.txt`.
## Research implementation and benchmark evidence

The paper directory is preserved. The actual BharatDLM implementation, frozen checkpoints, corrected manifests, v2/v3 result exports, run logs, audit reports, method traces, and source-group bootstrap analysis are in [bharatdlm-reproducibility/README.md](bharatdlm-reproducibility/README.md). CSV results are losslessly Zstandard-compressed with a restore script; see its result index and checksums.

## Reproducibility milestone

The current CPU clean-install and saved-checkpoint inference path is documented in [REPRODUCIBILITY.md](REPRODUCIBILITY.md), [INSTALLATION.md](INSTALLATION.md), and [RUN_MODEL_LOCALLY.md](RUN_MODEL_LOCALLY.md). Exact tested dependencies are pinned in [requirements-lock-py312.txt](requirements-lock-py312.txt). The full training and complete 15-cell benchmark were not rerun as part of this milestone.
