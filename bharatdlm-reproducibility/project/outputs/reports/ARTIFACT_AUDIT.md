# Prepared artifact integrity audit

Audited the existing artifacts in place; no split was regenerated. The manifest SHA-256 matches its recorded digest. The schema is documented in `MANIFEST_SCHEMA.md`.

- Rows: 33,733.
- Row IDs: 33,733 unique; duplicate IDs: 0.
- Empty text: 0.
- Text not NFC: 0.
- Duplicate NFC text within a split: 0.
- Duplicate NFC text across sources: 0.
- Train/dev, train/test, and dev/test exact-text intersections: 0.
- Unique normalized records by split: train 30,359; dev 1,686; test 1,688.
- Per-source, split, and script counts: `data/source_split_script_counts.csv`.

PHINC source file SHA-256 and prepared file SHA-256 values are recorded in `data/preparation_metadata.json`. IndicCorpV2 was streamed; no full source-file SHA-256 is claimed. The manifest hash and exact selected record IDs bind the prepared Hindi sample. Source provenance and licenses are in `DATA_PROVENANCE.md`.
