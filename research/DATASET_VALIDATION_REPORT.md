# Dataset validation report

The baseline and metric work uses the corrected group/model-view-safe manifest already present in the project. Its SHA-256 is `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`. The recorded split is 30,338 train, 1,686 dev and 1,686 test rows. The prior artifact audit reports 33,710 rows total, no parent source groups crossing train/dev/test, no duplicate full texts or effective 64-character model views after the documented exclusions, and 23 model-view deduplications (18 PHINC, 5 IndicCorpV2).

The current n-gram count vocabulary is formed only from `text[:64]` for rows whose split is train; it contains 271 codepoints and is serialized separately with a canonical JSON SHA-256. The test mask CSV is joined by `record_id` to test rows, and the evaluation checks every target position against the same saved model-position output. No dev or test text contributes counts.

The new mask-202 run includes 47,193 masked targets across 1,686 records: 28,705 IndicCorpV2 positions and 18,488 PHINC positions. The earlier v2 mask-101 sanity reproduction has 47,308 positions (28,765 IndicCorpV2; 18,543 PHINC) for each of the three model seeds. Masked positions, not visible positions, are the denominator.

Dataset provenance and license statements are retained in `bharatdlm-reproducibility/project/outputs/reports/DATA_PROVENANCE.md`. PHINC is attributed under its dataset card license. The prior audit cautions that IndicCorpV2's corpus-level CC0 statement does not independently resolve the rights of every upstream source. No dataset was downloaded or modified in this milestone.
