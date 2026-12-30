# AksharaDLM prototype proposal

## Research question

Does a structured Hindi Devanagari grapheme/akshara state representation improve masked reconstruction under matched training data and compute versus Unicode codepoints and subwords?

## State and objective

Let a text be segmented into units `x_1,...,x_L` under a frozen, versioned segmenter and vocabulary `V`. For an absorbing-mask corruption at rate `t`, independently replace eligible units with `[MASK]` (with a forced-mask fallback only when needed). Train a bidirectional denoiser with masked-unit cross entropy, explicitly identifying this as a denoising objective unless a separate unbiased likelihood-bound derivation proves otherwise. Compare codepoint and cluster segmentations under the same underlying source records, split and corruption draws. Because unit counts differ, report both per-masked-unit accuracy and character-span restoration; do not compare token perplexities across incompatible vocabularies.

## Segmentation and validity

Unicode extended grapheme clusters are an operational Unicode segmentation, not a linguistic akshara gold standard. A Hindi akshara analyzer may need rules for consonant/virama conjuncts, nukta, dependent vowels, anusvara, visarga, chandrabindu, joiners and punctuation. Do not treat matras as independent substitutable tokens where that would produce invalid strings. For an initial experiment, preserve units from the reference segmentation and mask complete units; decode by concatenation. More ambitious state-dependent transitions require a formally specified valid-state set and must not be claimed before validation.

## Validation plan

Create a manually adjudicated sample across sources and orthographic categories. Measure segmentation boundary precision/recall and disagreement. Unit tests cover combining-mark sequences, consonant clusters, nukta, punctuation, whitespace and round-trip concatenation. Train separate vocabularies/checkpoints for each representation. Keep the original 64-codepoint checkpoint untouched.

## Closest-work review and novelty

Before any novelty statement, compare discrete diffusion language models including MDLM, MD4, SEDD, ReMDM, SCDD, XDLM and discrete flow matching, plus byte/grapheme/subword restoration. This note does not establish novelty. No AksharaDLM model was trained in this milestone.
