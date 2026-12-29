# Manifest schema

`data/combined_train_dev_test_manifest.csv` is the frozen split source of truth. Its SHA-256 is `99936ef85925f1d1b3553427d801f87d394d6696835c5b1dfe7d50593d9f0592`.

| Field | Meaning |
|---|---|
| `row_id` | Stable source row ID: PHINC CSV row number or IndicCorpV2 shard, line, and segment index. |
| `source_corpus` | `PHINC` or `IndicCorpV2`. |
| `script` | Unicode heuristic label (`roman`, `devanagari`, or `mixed`); not a language-identity label. |
| `text` | Stripped, Unicode NFC-normalized source sentence/segment. |
| `split` | Frozen `train`, `dev`, or `test` assignment. |

Training reads only `train`; vocabulary is derived only from train text. Dev selects checkpoints and configurations. Test rows are available only through explicit test evaluation/benchmark mode. Real benchmark mode requires `--manifest` and rejects legacy internal split fallback. Checkpoints bind to the full manifest hash, split counts/digests, source text digests, preprocessing fingerprint, and vocabulary digest.
