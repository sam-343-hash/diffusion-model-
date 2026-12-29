# Next research direction

Prioritize a fair, source-aware evaluation of local count baselines and a carefully validated Hindi grapheme experiment. First freeze smoothing/backoff choices using dev only and evaluate the predeclared configurations across existing mask seeds as exploratory sensitivity. Then acquire or construct a new source-group-disjoint test set before confirmatory claims.

For AksharaDLM, start with a manually inspected segmentation sample and compare Unicode codepoints, Unicode extended grapheme clusters and a documented akshara analyzer. Report disagreements; do not imply segmentation correctness without adjudication. Match training characters/bytes, model capacity and compute as closely as practical, and create new vocabularies/checkpoints per representation.

The hypothesis is rejected if the structured representation does not improve masked reconstruction or robustness on new held-out sources after segmentation errors and compute are accounted for. An advantage on existing v2/v3 test rows alone is insufficient.
