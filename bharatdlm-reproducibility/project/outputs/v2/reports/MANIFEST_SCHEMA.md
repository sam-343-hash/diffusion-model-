# Corrected manifest schema

`data/group_modelview_v2_manifest.csv` has one retained record per row:

- `row_id`: stable source record identifier.
- `source_corpus`: PHINC or IndicCorpV2.
- `script`: Unicode-range heuristic label.
- `source_group_id`: PHINC record ID or IndicCorpV2 source filename plus original line number.
- `text`: original stripped, NFC-normalized record text.
- `effective_model_view_sha256`: SHA-256 of `NFC(text)[:64]`.
- `split_configuration`: serialized split algorithm, seed, grouping, model-view rule, deduplication order, and target fractions.
- `split`: train, dev, or test.

The Python loader recalculates the model-view digest and rejects repeated full texts, repeated effective model views, non-NFC strings, duplicate IDs, cross-split source groups, missing source representation, malformed counts and checkpoint mismatches.
