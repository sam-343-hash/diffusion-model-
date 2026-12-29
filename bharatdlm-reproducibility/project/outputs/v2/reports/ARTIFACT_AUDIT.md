# Corrected artifact audit

`reports/FINAL_AUDIT.json` records the computed manifest and result checks. It confirms 33,710 rows; 33,710 unique full texts and effective model views; zero cross-split source groups; 1,686 test records per model; 32,034 item-method rows and 898,852 position rows per model; identical record IDs and mask positions across seeds; and successful hook checks. All 10,116 forward-call-matched controls per model had zero call mismatch.

Each checkpoint was loaded and verified against the current manifest SHA-256, split counts and text digests, source-group split digests, preprocessing settings, and vocabulary digest. Binding metadata is saved in `reports/checkpoint_bindings.json`.

The 10 safeguard tests are in `tests/test_manifest.py` and their execution log is `logs/unit_tests.log`. `logs/smoke_final.log` verifies the synthetic software path only and is not research evidence. The corrected-data real pilot is in `logs/pilot/` and likewise is only procedural validation. Full test results are in `test_results/`.
