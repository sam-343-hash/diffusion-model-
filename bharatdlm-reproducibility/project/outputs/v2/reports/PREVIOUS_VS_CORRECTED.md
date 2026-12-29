# Previous sentence split and corrected group split

The earlier output set is preserved unchanged and marked preliminary/superseded. Its manifest split individual sentence-like records; it had 1,232 IndicCorpV2 source lines spanning multiple splits, covering 7,847 retained segments. Eight 64-code-point model inputs (16 records) also repeated across split boundaries. The independent audit additionally clarified that its `final_accuracy` was macro per-record accuracy.

The corrected benchmark removed 23 duplicate effective model inputs before assignment, grouped every IndicCorpV2 line's retained segments together, and assigns each PHINC record as a group. It has 33,710 records (30,338/1,686/1,686) and no cross-split full-text, model-view, or group overlap. The 23 removed rows (18 PHINC, 5 IndicCorpV2) and every group assignment are auditable in the CSV files under `data/`.

| Method | Previous sentence-split macro mean | Corrected group-split macro mean (training-seed SD) | Corrected pooled micro mean |
|---|---:|---:|---:|
| Baseline | 0.183049 | 0.180120 (0.002534) | 0.181548 |
| CGR token stored | 0.183049 | 0.180118 (0.002550) | 0.181548 |
| CGR word stored | 0.183069 | 0.180167 (0.002522) | 0.181583 |
| CGR token entropy | 0.183049 | 0.180114 (0.002545) | 0.181541 |
| CGR token probed | 0.183049 | 0.180112 (0.002546) | 0.181541 |
| CGR word probed | 0.183085 | 0.180167 (0.002522) | 0.181583 |
| CGR word probed joint | 0.183085 | 0.180167 (0.002522) | 0.181583 |

These are two different test compositions and training splits, so the changes are descriptive, not a causal estimate of how much grouping changes accuracy. Old and corrected rows are stored separately in their respective result directories; the comparison CSV contains labels and does not pool them.
