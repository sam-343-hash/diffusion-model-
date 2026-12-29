# Experiment status

Branch: `codex/research-benchmark-foundation`, based on the isolated prior foundation work. Current milestone includes actual source audit, corrected confidence/error-detection metrics across 15 v3 cells, regression tests, fixed left and bidirectional n-gram baselines, one mask-202 benchmark with exact baseline predictions and paired correctness outcomes, professional research notes, and a CSV-backed static dashboard generator.

The baseline experiment uses train-only counts and the corrected manifest. It has one masking seed and reuses the already-inspected held-out records; all metrics are exploratory. New output directories do not overwrite historical experiments.

Not completed: dev tuning, all-mask n-gram runs, new source-group-disjoint confirmatory set, actual neural checkpoint reevaluation (PyTorch missing), causal next-character evaluation, Transformer/MDLM baselines, context/objective experiments, human-validated akshara segmentation, synthetic restoration validation, source-group inference for the new n-gram comparison, flow-matching implementation, exact-string BharatDLM metrics and a live web server. No large neural training was launched.
