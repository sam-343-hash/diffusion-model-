# Baseline implementation report

The reusable `character_baselines.py` fits train-only character unigram, bigram, trigram and 5-gram conditional counts. Order `n` predicts from up to `n-1` preceding visible characters; contexts containing a mask back off to a shorter context, then to the smoothed training unigram. Additive smoothing is 0.1 over the training-derived alphabet; ties resolve by Unicode codepoint. The majority-character baseline chooses the training unigram mode. The fixed always-space baseline predicts U+0020. All models use the existing 64-character view and exactly the positions listed in one saved mask manifest.

Command (from repository root):

```sh
python3 bharatdlm-reproducibility/project/outputs/research/character_baselines.py \
  --manifest bharatdlm-reproducibility/project/outputs/v3_mask_robustness/data/group_modelview_v2_manifest.csv \
  --mask-manifest bharatdlm-reproducibility/results/csv-json/outputs/v3_mask_robustness/results/train13_mask202_test/mask_manifest.csv.zst \
  --output bharatdlm-reproducibility/project/outputs/research/baseline_results_mask202.csv
```

Observed on the 47,193 masked positions from mask seed 202, with 30,338 training records and 1,686 test records: always-space 8,342/47,193 = 17.676%; character unigram/majority 17.676%; bigram 21.558%; trigram 24.247%; 5-gram 26.017%. These are descriptive results from a single mask seed. They do not establish superiority to BharatDLM and are not directly comparable to a paper number from another mask set unless IDs, positions, view and denominator match.

Saved BharatDLM on that same cell: 8,601/47,193 = 18.225% micro accuracy. Source counts: IndicCorpV2 5,334/28,705; PHINC 3,267/18,488. The mask-202 always-space source counts are in the CSV output. Difference between the 5-gram and saved model on this one mask is +7.792 percentage points; this is a baseline implementation check, not a scientific claim. No hyperparameters were tuned on test data; alpha and orders are fixed in code.

The `majority_character` and `char_1gram` are intentionally the same estimator under this interface, so they should not be presented as distinct baselines.
