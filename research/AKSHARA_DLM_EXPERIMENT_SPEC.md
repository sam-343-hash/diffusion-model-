# AksharaDLM representation study: specification before implementation

## Research question

Does representing Hindi text as orthographic aksharas improve masked reconstruction over codepoints or Unicode grapheme clusters, under the same source text, record split, mask spans, parameter budget, and training compute? A second question is whether an explicit structured model of within-akshara composition adds value beyond ordinary akshara tokenization. Neither question is answered by the current BharatDLM results.

## Representation choices

| Unit | Definition | Main benefit | Main risk |
|---|---|---|---|
| Unicode code point | NFC scalar values | Simple, deterministic, broad coverage | Splits combining sequences and orthographic units |
| Extended grapheme cluster | Unicode grapheme segmentation | User-perceived text units, general Unicode algorithm | Not guaranteed to match Hindi orthography; versioned Unicode behavior |
| Hindi akshara | Language-specific orthographic syllable segmentation | Aligns consonant, vowel sign, virama, and modifiers | Requires a documented parser and ambiguous/malformed-input policy |

All representations must preserve reversible source-span mappings. Masks are sampled on source spans, then mapped to whole units per condition. Report both unit accuracy and source-codepoint/span accuracy; do not compare different denominators as though they were the same task.

## Segmentation conformance suite

Freeze expected boundaries and Unicode versions for:

- independent vowels and consonants: `अ`, `क`, `आ`;
- dependent vowel signs: `कि`, `कु`, `कृ`, `कौ`;
- virama and conjuncts: `क्`, `क्ष`, `त्र`, `ज्ञ`, `क्त`, `स्त्र`;
- nukta: `क़`, `ड़`, `फ़`;
- anusvara, chandrabindu, visarga: `कं`, `कँ`, `कः`;
- joiner and non-joiner sequences: `क्‍ष`, `क्‌ष`;
- punctuation, danda, digits, whitespace, and mixed Latin/Hinglish strings;
- precomposed/NFC and decomposed inputs;
- isolated combining marks, malformed sequences, and empty text.

Each case should assert unit boundaries, round-trip equality, normalization behavior, and stable source spans. Human-reviewed Hindi orthographic expectations should accompany the machine tests.

## Structured transitions hypothesis

Ordinary akshara tokenization treats each akshara as an atomic symbol. A structured variant could factor a unit into consonant base, nukta, virama/conjunct chain, vowel sign, and optional nasal/visarga marks, with a constrained composition or transition model. Benefit must be tested against an akshara-token baseline with matched parameter count and training steps. If the structured version is equivalent to standard tokenization or only adds a different vocabulary, it is not a distinct methodological contribution. Do not claim novelty before reviewing relevant segmentation and discrete diffusion literature.

## Controlled experiment plan

1. Freeze one corrected source-group-safe train/dev/test manifest and publish its digest.
2. Implement deterministic reversible segmenters and pass the conformance suite before model training.
3. Train codepoint, grapheme, and akshara models on identical records and source-span mask samples, with three fixed initialization seeds. Tune all hyperparameters on dev only.
4. Match parameter count and measured training FLOPs or optimizer updates, and report both. Keep the same corruption schedule and denoising budget.
5. Compare masked-span accuracy, source-codepoint accuracy, character F1, CER after restoration, exact-record restoration, and script/source strata. Use record-paired source-group bootstrap intervals; average repeated masks within record before resampling.
6. Reserve the test set until the configuration is frozen. A later test reuse must be labelled exploratory.
7. Only after the representation comparison, test the structured transition model against ordinary akshara tokenization with all other settings fixed.

## Implementation contract

The implementation must store the raw and normalized text, segmentation units, and start/end offsets; never infer a masked span from post-normalized text without a mapping. Unknown and malformed units need explicit fallback tokens. The data loader must reject source-group leakage. Prediction artifacts must include per-target predicted IDs/strings, so text restoration and CER can be recomputed. Report vocabulary coverage and UNK rates by source and script.
