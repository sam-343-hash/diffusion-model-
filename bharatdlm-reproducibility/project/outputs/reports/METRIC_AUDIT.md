# Result metric audit

Audited all three full held-out result sets after export.

- Per training seed: 32,072 item-method rows, 904,058 position rows, 1,688 mask-manifest rows.
- The primary numeric metrics (`final_accuracy`, `first_commit_accuracy`, `network_calls`, `sequence_evaluations`, `seconds`) were finite for every item-method row.
- All 32,072 hook checks per seed passed; observed call and sequence counts equal the sampler counters.
- All 10,128 forward-call-matched rows per seed had `call_mismatch = 0`.
- All random controls had the same aggregate remasked-unit count as the paired parent method; different word lengths can change character-position counts.
- Paired comparison CIs and confidence analyses were finite.
- Confidence-bin rows with no positions have `first_commit_accuracy = NaN` (152 empty bins per seed across 380 method/bin rows); these are retained as empty/N/A bins, not treated as zero accuracy.
- `call_mismatch` and `paired_network_calls` are NaN in item rows without a paired control (baseline and direct CGR rows); these fields are not defined for those rows. Compute-matched rows have finite zero mismatch.

No primary evaluation metric was calculated from an empty set or non-finite item outcome.
