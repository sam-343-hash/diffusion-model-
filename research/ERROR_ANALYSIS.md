# Descriptive error analysis

## Method

The analysis uses the corrected manifest's NFC 64-codepoint view and the same held-out target positions used in the matched baseline comparison. Target-character frequency is counted over training-split codepoints in those 64-codepoint views. Word-boundary labels are whitespace-delimited codepoint positions: whitespace, word-initial, word-final, word-internal, or a one-character word. Local context counts contiguous visible codepoints on each side, stopping at the nearest mask or sequence boundary, capped at four. Local mask density counts other masks within four codepoints on either side. Masked-span length counts the contiguous run containing the target.

N-gram rows pool the five masks. BharatDLM baseline correctness pools its three saved training seeds and five masks. Positions repeat across masks and are descriptive, not independent observations. The DLM outputs do not contain decoded character IDs, so this analysis compares accuracy only.

## Findings

| Stratum | Bucket | Positions for 5-gram | Bidirectional 5-gram accuracy | BharatDLM pooled accuracy |
|---|---:|---:|---:|---:|
| Training character frequency | 1 | 0 | N/A | N/A |
| Training character frequency | 2–5 | 12 | 16.67% | 0.00% |
| Training character frequency | 6–20 | 48 | 10.42% | 0.00% |
| Training character frequency | 21–100 | 155 | 10.97% | 0.00% |
| Training character frequency | over 100 | 235,938 | 33.99% | 18.03% |
| Word boundary | whitespace | 41,742 | 86.92% | 98.50% |
| Word boundary | word-initial | 43,421 | 20.60% | 1.27% |
| Word boundary | word-final | 43,556 | 22.02% | 0.22% |
| Word boundary | word-internal | 105,773 | 23.85% | 0.74% |
| Left visible context | 0 | 120,528 | 25.63% | 17.98% |
| Left visible context | 1 | 58,843 | 35.04% | 17.91% |
| Left visible context | 2 | 28,815 | 45.39% | 18.42% |
| Left visible context | 3 | 14,151 | 54.48% | 18.11% |
| Left visible context | 4 | 13,816 | 57.30% | 17.78% |
| Right visible context | 0 | 120,474 | 25.55% | 17.75% |
| Right visible context | 1 | 58,811 | 35.10% | 18.26% |
| Right visible context | 2 | 28,814 | 45.51% | 18.12% |
| Right visible context | 3 | 14,197 | 54.40% | 18.56% |
| Right visible context | 4 | 13,857 | 57.37% | 18.50% |
| Nearby mask density | 0–2 | 44,056 | 46.91% | 16.93% |
| Nearby mask density | 3–5 | 161,708 | 32.53% | 18.19% |
| Nearby mask density | 6–8 | 30,389 | 22.82% | 18.67% |
| Contiguous masked span | 1 codepoint | 61,020 | 49.53% | 17.94% |
| Contiguous masked span | 2–3 codepoints | 103,903 | 31.28% | 17.85% |
| Contiguous masked span | 4+ codepoints | 71,230 | 24.55% | 18.31% |

## Interpretation limits

The 5-gram's accuracy rises sharply with available contiguous local context and declines with local mask density and longer masked spans. That pattern is consistent with a local count model's backoff rules; it does not establish general language-generation superiority. BharatDLM accuracy is much higher on spaces than on non-whitespace word positions in these saved outputs. This is a descriptive failure pattern, not a causal explanation of training behavior.

Rare character buckets contain very few positions compared with the over-100 bucket, so their observed rates are unstable. The source mix, repeated records, and repeated masks remain fixed. There are no source-group bootstrap intervals for these post-hoc subgroups, and subgroup testing was not used to select or tune methods.

The executable audit and all grouped counts are in `benchmarking/scripts/error_analysis_strata.py` and `benchmarking/results/all-mask-analysis/error_analysis_strata.csv`.
