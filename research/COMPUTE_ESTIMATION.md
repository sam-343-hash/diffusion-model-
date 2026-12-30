# Compute and execution record

Host architecture observed: ARM64 Apple Silicon; exact CPU model and total RAM were not exposed by the available `sysctl` calls. At inspection, the data volume showed 21 GiB free. Python is 3.14.6. PyTorch import failed (`ModuleNotFoundError`), so CUDA/MPS support through PyTorch could not be queried and no neural checkpoint inference or training was run. The baseline and metric work ran on CPU with Python, NumPy/scikit-learn and Zstandard.

The committed-source fixed-alpha count-baseline run fitting the train-only vocabulary and left/bidirectional n-gram counts and evaluating 47,193 masked targets took 152.59 seconds (`real`, 150.37 CPU user seconds). The dev-tuned alpha-0.01 test evaluation took 152.14 seconds (`real`, 150.13 CPU user seconds). An earlier pre-commit exploratory pass took 227.50 seconds and is kept separately. The committed-source full 15-cell confidence recomputation, 375 method-cell outputs and reliability bins took 101.82 seconds wall time. No large neural model was launched.

No extrapolated training runtime is given because PyTorch is unavailable and a tiny CPU pilot would not reliably predict longer-context or larger-model training. Before any new neural training, provision an environment with pinned PyTorch, record CPU/GPU/RAM, run a small training pilot and obtain approval for the measured budget.
