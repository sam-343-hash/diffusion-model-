# Data provenance

Acquisition timestamp: 2026-10-11 UTC (see `data/preparation_metadata.json`).

## PHINC

Source: [LingoIITGN/PHINC](https://huggingface.co/datasets/LingoIITGN/PHINC), direct `PHINC.csv` file. The current Hub card reports 13,738 sentence pairs and CC BY 4.0. The source file SHA-256 and exact retained counts are in preparation metadata. The paired English translation was not used. Attribution: Srivastava and Singh (2020), “PHINC: A Parallel Hinglish Social Media Code-Mixed Corpus for Machine Translation,” W-NUT 2020, https://aclanthology.org/2020.wnut-1.7/. CC BY 4.0 attribution is required.

Observed rows: 13,738. Excluded: 0 empty, 3 under 8 Unicode code points, 2 exact normalized duplicates. Retained: 13,733. Text was stripped at both ends and normalized to Unicode NFC. PHINC is user-generated social-media text; its card warns that examples may be biased or offensive and the English translation should not be treated as the model input. This corpus includes English-dominant Roman text, so Roman script is not a reliable Hinglish label.

## IndicCorpV2 Hindi

Source: [AI4Bharat IndicCorpV2](https://huggingface.co/datasets/ai4bharat/IndicCorpV2), configuration `indiccorp_v2`; inspected file layout identified `data/hi-1.txt`, `data/hi-2.txt`, and `data/hi-3.txt`. Each file is approximately 26.7 GB. The preparation script streamed from `hi-1.txt` and stopped after 20,000 retained unique Hindi segments, without downloading the full file. The Hub card says datasets created as part of the work are CC0 and associates this corpus with the ACL 2023 paper. Citation: Doddapaneni et al. (2023), “Towards Leaving No Indic Language Behind: Building Monolingual Corpora, Benchmark and Models for Indic Languages,” ACL 2023, https://aclanthology.org/2023.acl-long.693/.

Observed: 20,264 segments considered. Excluded: 184 under 8 code points, 9 without a Devanagari character, 71 exact duplicates. Retained: 20,000. Segments were NFC normalized; the source is line-oriented text and segmentation used Devanagari danda, `!`, `?`, and line boundaries. This is minimal boundary splitting, not a linguistically validated Hindi sentence segmenter. The deterministic sampling is the earliest eligible unique records in source order; this may bias the sample to the beginning of the source shard.

## Splits and counts

Exact normalized duplicates are removed within each source before splitting. The fixed split seed is 20261011. Sources were shuffled separately and assigned 90% train, 5% dev, and the remainder test. The manifest check found 33,733 rows and zero exact-text intersections between train/dev, train/test, or dev/test.

| Source | Train | Dev | Test | Total |
|---|---:|---:|---:|---:|
| PHINC | 12,359 | 686 | 688 | 13,733 |
| IndicCorpV2 Hindi | 18,000 | 1,000 | 1,000 | 20,000 |
| Total | 30,359 | 1,686 | 1,688 | 33,733 |

The CSV manifest preserves source IDs and source labels. Script labels use Unicode range heuristics only. Source-group reporting is essential because PHINC's Roman rows are not all necessarily Hinglish.

## Artifact digests

SHA-256 values for downloaded PHINC and generated corpus/split files are recorded in `data/preparation_metadata.json`. IndicCorpV2 is streamed; no complete source-file digest is claimed. The generated Hindi sample digest is provided for exact reproducibility of the acquired sample.
