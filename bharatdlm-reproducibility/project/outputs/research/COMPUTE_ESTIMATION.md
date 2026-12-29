# Compute and execution status

Host observed for this foundation work: Apple Silicon Mac, 23 GiB free on the mounted data volume at inspection, Python 3.14.6. PyTorch is not installed in the active interpreter; CUDA/MPS model training was therefore unavailable here. Existing result analysis used Python, NumPy, scikit-learn and the system Zstandard executable. The 15-cell confidence recomputation streamed compressed position files rather than materializing the multi-gigabyte aggregate.

The n-gram run used the frozen 30,338-record train split and one 47,193-position mask cell. It completed in about 8 seconds in this environment. No retraining or expensive model was started. Full deep-model baseline training, context sweeps, objective ablations, or flow-matching experiments need a separately provisioned PyTorch environment and an approved compute budget.
