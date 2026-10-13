# Source changelog

## Reproducible package correction

The supplied `document.zip` contained only `document.tex`; the supplied manuscript's token-entropy paragraph also repeated an incomplete sentence immediately before Equation (3). The separately preserved source package corrects that paragraph and explicitly defines the entropy normalization constant to match the implementation in `outputs/v3_mask_robustness/tiny_dlmver2.py`. A `samepage` wrapper keeps the short explanation with its displayed equation when possible.

No benchmark results, scientific claims, data, tables, or other manuscript sections were intentionally changed. The corrected source is packaged with its recovered bibliography, the unmodified ACL style and bibliography files, the licensed Noto Sans Devanagari font and license, and relative-path build instructions. Source and original-input hashes are recorded in `SHA256SUMS.txt`.
