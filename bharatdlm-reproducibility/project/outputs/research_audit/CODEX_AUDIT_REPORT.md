# BharatDLM v2/v3 independent audit

## Executive verdict

The v3 grid is present and the principal published aggregate tables independently recompute from the cell CSVs. The v3 SHA-256 manifest’s 228 entries were all found and matched their recorded sizes and digests. The corrected split manifest hash, checkpoint bindings, test record coverage, and deterministic masks were independently checked by `audit_recompute.py` (rerun command below). Four targeted word-CGR tests pass.

No shared-path or score-calculation bug is established in the three word-level CGR methods. The code implements distinct score functions: stored confidence is the minimum stored top-token probability across generated positions in a word; probed confidence is the minimum probability of each current character when that character alone is hidden; joint-probed confidence is the product of current-character probabilities when all generated positions in the word are hidden together. The scores differ in reproducible real-checkpoint traces, especially for multi-character units. They often select the same unit in the sampled traces because only one eligible word is present at a decision, and one-character units make the probed and joint-probed equations identical. The benchmark’s per-record summaries are correspondingly very close. This is evidence of similar observed behavior, not proof that all decoded outputs are identical: prediction token IDs and complete decision traces were not saved in the original cell CSVs.

The main inferential limitation is the paired bootstrap unit. The v3 code correctly averages repeated mask-seed differences within each record ID before training-seed and all-grid bootstraps, so it does not count repeated masks as independent examples. It then bootstraps record IDs independently. Multiple IndicCorpV2 segments can share a `source_group_id`, so the intervals do not account for within-source-line dependence and may be too narrow. Recompute group-clustered intervals before using inferential language in a paper.

The v3 extension remains post-hoc exploratory: it reuses the held-out examples and checkpoints after v2 test results were inspected. It is not an independent test. CGR does not show a consistent improvement in the saved results. No paper manuscript or bibliography file was found in this workspace, so manuscript claims could not be compared.

## Verified inventory and execution provenance

- Workspace: the supplied Codex project’s `outputs/` directory; it has no local `.git` directory. Git resolves upward to the machine’s home directory, which is not a useful project-level repository boundary. Do not infer a clean project commit from that Git root.
- v2 and v3 experiment sources are `outputs/v2/tiny_dlmver2.py` and `outputs/v3_mask_robustness/tiny_dlmver2.py`. They have different SHA-256 digests and version-4 checkpoints. `outputs/tiny_dlmver2.py` is a third, older version-3 copy and cannot load the v2/v3 checkpoints; it was not used for this audit’s real-checkpoint trace.
- Frozen manifest: `outputs/v2/data/group_modelview_v2_manifest.csv` and its v3 copy; SHA-256 `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`.
- Frozen training checkpoint hashes: seed 13 `6978cb79b0ef9154e16271e74cdaff35ed3d0191552fecbac7e96ff4ec08adba`; seed 21 `4b81419d397fc0a3e423924c8cca5386af1c4af231fb804a337ccf47b7267241`; seed 42 `8ea30daf3cb694e9d2bfccd0b0d48041110357dbb54d36be2db12af8c3049414`. Checkpoint files under v2 and v3 match these hashes and bind the same manifest digest.
- v2 and v3 share the corrected 30,338/1,686/1,686 train/dev/test split, the three frozen checkpoints, threshold 0.4, budget 1, 16 steps, remask cap 1, one extra pass, and 0.5 mask rate. v2 evaluated mask seed 101. v3 evaluates seeds 202/303/404/505/606 and adds six productive MC-dropout controls per cell (25 methods total versus 19 v2 methods). V3 is a repeated-mask extension over the same held-out IDs.
- The v3 final report, JSON validation, completion markers, cell outputs, run logs, aggregate CSVs, environment record, and SQLite ledger are present. The once-incomplete status file now clearly preserves the earlier 7/15 checkpoint and links to the final report; it is historical rather than contradictory.
- The v3 result contains 15 completion markers and 42,150 item-method rows per cell. The independent audit checks 632,250 item-method keys, 17,711,475 position rows, 25 methods per cell, duplicate/lost item keys, baseline-paired masks, confidence summaries, and bootstrap tables.

## Method and control interpretation

MC-dropout uses `softmax(logits)` on each stochastic forward pass and averages probability tensors before choosing tokens; it does not average logits. The code counts model invocations in `network_calls` and batch rows in `sequence_evaluations`. MC samples are one sequence each; its observed target sequence-evaluation counts equal the requested budgets. The audit JSON and per-cell budget-validation CSVs show positive per-item dropout variance and zero remasking. The forward-call idle control reaches the target number of model invocations by scheduled or padded idle forwards. Neither control establishes equal FLOPs or equal wall time. FLOPs were not measured.

Use the names **sequence-evaluation-matched MC-dropout control** and **forward-call-matched idle diagnostic**. Do not call either “fully compute-matched.” Report network calls, sequence evaluations, idle evaluations, productive stochastic evaluations, and wall-clock time separately.

## Data and scientific validity

The manifest audit finds 33,710 records, no split-crossing parent groups, no duplicate full texts or 64-character model views, and the expected source-specific split counts. All 23 post-preparation model-view deduplications are enumerated: 18 PHINC and 5 IndicCorpV2 rows. Initial preparation separately documents PHINC exclusions of 3 short and 2 exact duplicates, and IndicCorpV2 exclusions of 184 short segments, 9 without Devanagari, and 71 exact duplicates. The source preparation and audit CSVs support these counts.

The saved data documentation cites PHINC CC BY 4.0 and IndicCorpV2 CC0. The [PHINC dataset card](https://huggingface.co/datasets/LingoIITGN/PHINC/blob/main/README.md) displays CC-BY-4.0; the [AI4Bharat IndicCorpV2 card](https://huggingface.co/datasets/ai4bharat/IndicCorpV2) says datasets created by the work are CC-0. This audit checked those publisher/author cards on 2026-10-12. PHINC attribution is required; IndicCorpV2’s blanket corpus statement does not resolve provenance of every upstream text. Preserve this qualification.

Confidence AUROC is a ranking statistic for normalized-entropy confidence versus first-commit correctness on masked positions. It is not calibration, correctness probability, or evidence of downstream utility. First-probability bins are descriptive calibration summaries. See the recomputation note for bootstrap dependence and the need for source-group-clustered sensitivity analysis.

The frozen threshold and budget are documented as selected on dev. The v3 report and scripts state that test results did not tune settings; the v3 protocol settings match the frozen v2 settings. The independent analysis confirms that the v2 comparison is descriptive, not an independent-test comparison.

## Checks run and limits

Run from the project workspace:

```sh
PYTHONPATH=work/pydeps python3 outputs/research_audit/audit_recompute.py
PYTHONPATH=work/pydeps python3 outputs/research_audit/trace_word_cgr.py
PYTHONPATH=work/pydeps python3 -m unittest discover -s outputs/research_audit/tests -v
```

The aggregate audit independently recomputes per-cell macro/micro accuracy, pooled micro accuracy, per-training-seed and per-mask-seed means, paired differences and their saved 2,000-draw record-bootstrap intervals, plus all 375 cell-method confidence AUROCs and lowest-confidence-decile accuracies. It reads one cell’s position CSV at a time; it does not load the 3.3 GB combined position export into memory. The SHA verifier read all 22,014,896,921 bytes represented by the manifest and found no missing/mismatched entries.

Not run: full retraining or test reevaluation; source-group-clustered bootstrap; a comparison of exact decoded token strings across all methods (the original cell outputs do not persist generated token IDs); a manuscript/bibliography review (no such files found); an independent full rerun of the 15-cell experiment. No corrected benchmark branch was created because no implementation defect was established. The common threshold’s interaction with the different probed score scales is a methods-design concern for author review, not a proven code error.

See [METHOD_TRACE_DIAGNOSTICS.md](METHOD_TRACE_DIAGNOSTICS.md), [RESULTS_RECOMPUTATION.md](RESULTS_RECOMPUTATION.md), and [ARTIFACT_PACKAGE_AUDIT.md](ARTIFACT_PACKAGE_AUDIT.md).
