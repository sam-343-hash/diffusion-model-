# Run diagnostic

This run was launched with the development selector's nested `selected_alpha_by_model` JSON, but the then-current evaluator expected a flat model-to-alpha map. It therefore fell back to its default alpha 0.1. The output is preserved for audit and reproduces the fixed-alpha run; it is **not** the dev-tuned test result. The evaluator now accepts and validates the nested schema. See the separate `char-ngram-mask202-tuned-6f039d8` run for the corrected execution.
