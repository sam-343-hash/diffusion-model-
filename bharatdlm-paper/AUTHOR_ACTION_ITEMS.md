# Author action items before submission

## Required author decisions and disclosures

- Replace `Anonymous Authors` only after confirming the complete author list, order, affiliations, and contact details. None are present in the project evidence.
- This draft was substantially produced with AI writing assistance. Human authors must critically revise the full paper, verify every scientific and language claim, take responsibility for it, and disclose writing/coding assistance and its scope using the current ARR submission form/checklist and policy. The review PDF intentionally has no acknowledgments or identifying details.
- Confirm funding, conflicts of interest, ethics-review status, data permissions, acknowledgments, originality, and prior/public submissions. The paper does not invent these declarations.
- Confirm the live NAACL/ARR submission cycle and system deadlines. The NAACL 2027 call lists the October 2026 ARR deadline as October 12 at 11:59 p.m. UTC−12 (AoE); verify eligibility and current system state before relying on it.

## Scientific, language, and data review

- Have a Hindi-fluent author verify the genuine Devanagari example, approximate transliteration, and English gloss. It is from the non-test IndicCorpV2 training row `indiccorp:hi-1.txt:10001:0`; it is not generated model output.
- Review the equations, objective denominator, forced-mask rule, probe contexts, remasking eligibility, shortlist, and selection order against `outputs/v3_mask_robustness/tiny_dlmver2.py`.
- Verify every reported number/table against the actual v2/v3 and audit outputs before any revision. Maintain the corrected manifest SHA-256 and do not mix in the superseded split.
- Keep v3 explicitly post-hoc exploratory: it reuses the v2 held-out records and checkpoints. Repeated masking seeds are not independent test sets; cluster intervals are conditional on the observed seeds and source groups.
- Do not claim exact decoded-output equality for word methods because generated token IDs were not retained. Do not call the controls fully compute-matched because FLOPs were not measured.
- Preserve PHINC attribution under CC BY 4.0. Review upstream source terms for IndicCorpV2; the card’s broad CC-0 statement does not resolve every upstream text right.
- Confirm that the narrow masked-character reconstruction task and low accuracy support the intended contribution. Results do not establish fluent generation, downstream utility, or broad Hindi/Hinglish capability.

## Formatting and submission version

- This package is an anonymized review version. The accepted/camera-ready version requires author metadata and the final-version ACL style settings, including removal of review line/page numbering as required.
- The seven-page PDF is within the current 8-page long-paper review limit, with references beginning on page 7. Recheck the current venue-specific template and page count after any author edits.
- Complete the current ARR Responsible NLP Research checklist, writing-assistance disclosure, and any submission-system declarations. Do not treat successful compilation as proof that the scientific work is submission-ready.
