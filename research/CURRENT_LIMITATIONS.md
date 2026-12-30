# Current limitations

- BharatDLM is a small 64-codepoint masked reconstructor, not a general language model.
- Test examples have already informed prior v2/v3 analysis; all such metrics are exploratory.
- N-gram results so far are one-mask experiments; no source-group or repeated-mask uncertainty interval is supplied for the new baseline comparison.
- The original position files store correctness and probabilities, not generated BharatDLM characters; exact paired string metrics cannot be reconstructed.
- No PyTorch in the active Python 3.14.6 environment; no neural checkpoint reevaluation or new training was done.
- No exact CER/WER, FLOPs, GPU utilization, grapheme segmentation accuracy, context ablation or confirmatory test result is available.
- ECE/Brier use top-1 confidence as a binary correctness forecast, not full multiclass probabilities.
- Bidirectional count baselines use a product-of-experts approximation from left and right conditional counts. This is a useful restoration baseline, not a normalized joint language model.
- The v3 five mask sets reuse records and are not independent datasets.
