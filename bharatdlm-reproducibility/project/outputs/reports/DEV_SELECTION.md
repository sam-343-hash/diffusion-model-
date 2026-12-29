# Development-only configuration selection

The grid was run on the dev split only, using the seed-13 3,000-step checkpoint, 24 balanced items (12 per source), and mask seeds 101, 202, and 303. The grid covered thresholds 0.2, 0.4, 0.6, 0.8 and budgets 1, 2, 4 with six non-variant CGR methods and both controls. It generated 12 configuration result sets.

All grid configurations had the same mean masked-character accuracy (0.1775502575). Since the quality metric tied, the selection rule was to minimize mean sequence evaluations, then network calls, then remasked positions. This selected threshold 0.4 and budget 4. The full per-configuration table is `DEV_GRID_CONFIGS.csv`; the frozen selection is `DEV_SELECTION.csv`.

This small dev subset is a compute-conscious pilot for selection, not a robust estimate. The pilot held-out test run used earlier defaults (threshold 0.5, budget 2) solely to verify the path; those pilot outputs were not used to select the final settings. Aksharantar row-level source/split/license records were not verified, so variant-aware CGR is omitted and H-B is not tested.
