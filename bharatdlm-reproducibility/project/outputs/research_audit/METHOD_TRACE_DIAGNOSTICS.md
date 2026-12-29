# Word-level CGR score and selection audit

## Code paths

The executed v3 implementation is `../v3_mask_robustness/tiny_dlmver2.py` (checkpoint format version 4). Its registry maps `cgr_word_stored`, `cgr_word_probed`, and `cgr_word_probed_joint` to `confidence_source` values `stored`, `probed`, and `probed_joint` respectively. The third older copy at `../tiny_dlmver2.py` has a different checkpoint version and was not used for the real-checkpoint diagnostics.

For each candidate word unit with generated positions `P`:

- **Stored:** `min(current_probability[p] for p in P)`. These are the top-token probabilities saved when each character was committed.
- **Probed:** mask each `p` separately, run the model, gather the probability of the current character at `p`, then use the minimum over `P`. This asks for each current character’s conditional probability with that position hidden while other word characters remain visible.
- **Joint probed:** mask all positions in `P` together, gather each current character’s log probability, sum those log probabilities, exponentiate, and clamp at 1. This is a product of conditionals from one jointly masked context, not an average of logits or probabilities.

Both probe methods first shortlist the `ceil(probe_fraction × number_of_units)` units with lowest stored minimum probability (stable index tie-break). The current default fraction is 0.5. Their probe score is computed only for that shortlist. Threshold selection keeps scores strictly `< threshold`, sorts `(score, unit_index)` ascending (stable original unit order on equal scores), and takes at most `budget` units. Random controls reuse the parent CGR’s per-step number of remasked units, not its exact selected word positions or remasked character count.

## Findings: distinct equations; same observed behavior is plausible

No duplicate implementation path or score alias was found. The unit tests use a controlled model that returns deliberately different character probabilities. They assert a `probed` score of 0.7 (minimum of 0.8 and 0.7), a joint score of 0.2 (product of 0.4 and 0.5), and a synthetic case where the two scores select opposite words under the actual selection code. All four tests pass against the v3 implementation.

The real-checkpoint traces in [METHOD_TRACE_DIAGNOSTICS.json](METHOD_TRACE_DIAGNOSTICS.json) use seed-13’s frozen checkpoint, mask seed 202, identical saved test masks, threshold 0.4, budget 1, 16 steps, remask cap 1, one extra pass, and eight test records (four from each source). In IndicCorpV2 record `indiccorp:hi-1.txt:10037:0`, a two-position word received stored/probed/joint scores approximately 0.063330/0.063150/0.005454. The selected positions were the same because it was the only eligible candidate at that step. For one-position units, probed and joint-probed necessarily use the same single-mask context; their scores are equal in several traces. The eight-record sample contains no decision with more than one candidate, so it does not empirically demonstrate different actual rankings on these examples. The synthetic ranking-reversal test verifies that distinct scores can alter selection when candidates compete.

In all 25,290 paired item rows per word-method comparison (15 cells × 1,686 records), the saved per-record macro accuracy matches for 25,289/25,290 stored-vs-probed rows, 25,289/25,290 stored-vs-joint rows, and 25,290/25,290 probed-vs-joint rows. Independent streaming checks of the raw position CSVs find that the exact set of remasked positions and the first-commit correctness vector match in all 25,290 pairs for each method pair. Final correctness vectors match in all probed-vs-joint pairs and in 25,289/25,290 pairs for each stored-vs-probed comparison. This is direct evidence that the implemented scoring differences did not change the persisted remasking-position sets or correctness outcomes on this test grid. It still cannot establish exact decoded-string equality or remask timing equality: output token IDs and per-step remask traces were not retained in the original CSV results.

## Scientific interpretation and follow-up

The strongest explanation supported by evidence is that the methods differ mathematically, but many eligible units contain one generated position and the budget is one. In the eight actual traces, every selection event has at most one candidate; when the candidate is the same, different scores cannot change the choice. The full-grid raw outputs independently show identical remasked-position sets for each pair, even though the original exports do not include the score/ranking traces needed to explain why for every decision.

There is also a methods-design concern: a minimum marginal character probability and a joint product over a multi-character word have different scales and depend differently on word length. Applying the same absolute threshold (0.4) to them is not scale-neutral. This concern is not evidence of an implementation defect, but a paper should define each score explicitly and report a dev-only sensitivity analysis by unit length and probe method before interpreting a direct method comparison. Do not tune against the already-inspected v3 test set.

Exact decoded output comparison remains unverified because the original per-cell files do not persist generated token IDs. Future runs should optionally save a compact trace of candidate unit spans, scores, rankings, threshold qualification, selected units, and generated token IDs for a small predeclared dev diagnostic set.
