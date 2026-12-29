# Environment and runtime

- macOS 26.6.2 / Darwin 25.6, arm64.
- Python 3.14.6; PyTorch 2.14.1.
- CUDA unavailable; MPS unavailable at runtime. Training and evaluation used CPU.
- Character vocabulary size 293; sequence length 64; 0.14M parameters.

| Training seed | Steps | Best dev step | Best dev weighted loss | Wall time | Peak RSS |
|---:|---:|---:|---:|---:|---:|
| 13 | 3,000 | 3,000 | 3.3590 | 31.0 s | 378,077,184 bytes |
| 21 | 3,000 | 3,000 | 3.3493 | 32.6 s | 362,496,000 bytes |
| 42 | 3,000 | 3,000 | 3.3516 | 37.7 s | 364,822,528 bytes |

| Test training seed | Test items | Mask seeds | Wall time | Peak RSS |
|---:|---:|---|---:|---:|
| 13 | 1,686 | 101 | 485.554 s | 707,723,264 bytes |
| 21 | 1,686 | 101 | 477.323 s | 707,608,576 bytes |
| 42 | 1,686 | 101 | 520.701 s | 707,330,048 bytes |

Complete command outputs are in `logs/`. Test wall time is reported per checkpoint; total was approximately 1,483.6 seconds. The mask seed is shared across methods and all three training seeds. One mask seed was used for final testing due CPU runtime; the dev grid and corrected-data pilot used three.
