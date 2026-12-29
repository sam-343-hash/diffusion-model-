# BharatDLM research progress brief

## Project question and current system

BharatDLM is a small (about 0.14M parameters in the frozen report) bidirectional character-level masked reconstructor for Hindi and Hinglish text. It was built to study confidence-guided remasking in a compact diffusion-style denoising setup. It is not a general-purpose or competitive language model.

The encoder uses character and absolute position embeddings, a bidirectional Transformer encoder, normalization and a vocabulary projection. Training samples a corruption rate, masks eligible character positions and applies inverse-rate weighted cross-entropy at masked targets. Generation commits predicted tokens iteratively; confidence policies may remask units. The score called normalized entropy confidence is `1-H(p)/log(V)`, distinct from top-1 probability.

## Data and evidence

The corrected split has 30,338 training, 1,686 dev and 1,686 test records. Sources are PHINC and AI4Bharat IndicCorpV2. Manifest SHA-256: `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`. Existing v2 uses one mask seed; v3 is a five-mask post-hoc extension on the same held-out records after prior test inspection. It is exploratory, not independent confirmation.

On the actual saved mask-202 positions (47,193), always-space scored 17.676%, and saved BharatDLM first-commit correctness was 18.225%. After selecting alpha on dev only, left-context n-grams scored 21.558%, 24.247% and 26.017%; bidirectional product-of-experts n-grams scored 26.322%, 31.604% and 34.043% for orders 2, 3 and 5. These are a first exploratory cell. The simple-baseline results challenge the current model on this task; they do not establish general superiority without full mask analysis and a new test set.

The confidence metric audit finds the earlier unqualified AUROC conflated top-1 probability and normalized entropy confidence. Across 15 saved baseline cells, their correctness AUROC means are 0.5275 and 0.5016 respectively. Error labels and confidence scores are both inverted for error detection. This changes interpretation of confidence quality; it is not a model-accuracy result.

The previously quoted 18.02% BharatDLM score is reproduced as the mean of saved v2 record-macro scores (18.012%). The quoted 17.73% always-space score did not match this audit's v2 mask-101 micro (17.794%) or record-macro (17.610%) result; the original aggregation source is not present in the artifacts.

## Weaknesses and open question

Current evidence is constrained by the 64-codepoint view, no saved exact decoded BharatDLM strings, limited model size/training evidence, weak confidence ranking, and inspected test results. N-gram models exploit local orthographic regularities and must be compared under common masks with source-group-aware uncertainty. Causal next-character likelihood is not equivalent to bidirectional masked reconstruction accuracy.

The next research question is whether a validated grapheme- or akshara-level state space improves Hindi masked restoration under matched data and compute. Unicode grapheme clusters and linguistically valid aksharas are not identical. Prior work and segmentation quality need review before novelty claims.

## Next experiments and falsification

1. Finish baseline variants and paired prediction validation; tune smoothing only on dev.
2. Run fixed baseline configurations across common mask seeds and report training/mask variation separately.
3. Obtain a new source-group-disjoint confirmatory test set.
4. Compare 64/128/256 views with independent vocabularies and checkpoints only after compute approval.
5. Build a manually checked Hindi segmentation sample before claiming akshara units.

Evidence against the hypothesis would include no masked-accuracy or robustness advantage over codepoint and n-gram baselines under matched compute, unstable gains across training/source seeds, or segmentation errors that dominate the effect. Evidence in favor would require a predeclared, source-group-aware advantage on new held-out data, not a pooled gain on v2/v3.
