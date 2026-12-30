# Run BharatDLM locally

The `reconstruct` command loads the existing seed-13 checkpoint and masks a codepoint span in a short NFC Hindi string. Offsets are zero-based Unicode codepoints and the end offset is exclusive.

From the repository root, after the tested environment is active:

```sh
python bharatdlm-reproducibility/project/outputs/v3_mask_robustness/scripts/reconstruct.py --checkpoint bharatdlm-reproducibility/project/outputs/v3_mask_robustness/models/seed13.pt --device cpu --text 'भारत की राजधानी दिल्ली है।' --mask-start 8 --mask-end 15 --denoise-steps 16 --seed 13
```

This exact command was run in the clean Python 3.12.14 / PyTorch 2.14.1 / NumPy 2.2.6 environment. Actual output:

```text
Input: भारत की राजधानी दिल्ली है।
Masked: भारत की □□□□□□□ दिल्ली है।
Reconstructed: भारत की         दिल्ली है।
[network_calls=7 remasked_positions=0]
```

The model filled this span with spaces. This is a successful inference-path test, not a successful language reconstruction. It demonstrates loading and running the checkpoint while preserving the visible context. The baseline sampling method, 16 denoising steps, and seed 13 are explicit in the command; they were not tuned here.

You can replace the quoted Hindi text and the `[start, end)` offsets. Keep the input NFC-normalized, at most 64 Unicode codepoints, and keep the span within the text. CPU is the verified device. GPU use is unverified here.
