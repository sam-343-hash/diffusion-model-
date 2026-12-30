# Project architecture and experiment flow

Historical implementation and v2/v3 outputs remain in `bharatdlm-reproducibility/project/outputs/`. New baselines and benchmark outputs are in `benchmarking/`. Audit and research specifications are in `research/`. The real-data dashboard generator and rendered page are in `research_dashboard/`.

The baseline path is: corrected manifest → train-only count estimation → frozen mask manifest → common target positions → prediction CSV → paired correctness comparison. Config records the manifest digest and mask seed. Each model is evaluated through the same mask list and target character. The current BharatDLM side of the pair is its saved `first_correct` outcome because historical CSVs do not include generated IDs.

Metric audit consumes compressed per-cell v3 position CSVs directly. It does not expand or mutate original results. Confidence rows preserve method × training seed × mask seed. Existing tests and reports remain untouched.

The main source still combines architecture, training, inference and command-line evaluation in one script. Extracting registry interfaces is future work; the new character count baselines are separate modules and do not change old checkpoint semantics.
