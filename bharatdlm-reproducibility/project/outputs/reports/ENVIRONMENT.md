# Environment and measured runtime

- OS/architecture: macOS 26.6.2 / Darwin 25.6, arm64.
- Python: 3.14.6.
- PyTorch: 2.14.1 (installed in the workspace-local runtime `work/pydeps`).
- CUDA: unavailable. MPS: build support present, runtime unavailable. All model work ran on CPU.
- Device selected explicitly: CPU.
- Training model: 0.14M parameters, vocabulary size 305, sequence length 64.

| Training seed | Steps | Best step | Final train weighted loss | Best dev weighted loss | Training wall time | Peak RSS |
|---:|---:|---:|---:|---:|---:|---:|
| 13 | 3,000 | 3,000 | 4.0691 | 3.3646 | 29.315 s | 343,998,464 bytes |
| 21 | 3,000 | 3,000 | 3.7096 | 3.3674 | 29.423 s | 351,453,184 bytes |
| 42 | 3,000 | 3,000 | 3.4402 | 3.3564 | 28.881 s | 349,388,800 bytes |

| Test run | Items | Mask seeds | Wall time | Peak RSS |
|---:|---:|---|---:|---:|
| 13 | 1,688 | 101 | 458.314 s | 574,783,488 bytes |
| 21 | 1,688 | 101 | 516.831 s | 575,668,224 bytes |
| 42 | 1,688 | 101 | 456.262 s | 578,043,904 bytes |

Full command logs are in `logs/`. The sampler's unconditional sample command completed but generated whitespace-only strings from the 100-step pilot; this small model should not be treated as a useful free-text generator. The held-out task evaluated masked-character reconstruction on real corpus records.
