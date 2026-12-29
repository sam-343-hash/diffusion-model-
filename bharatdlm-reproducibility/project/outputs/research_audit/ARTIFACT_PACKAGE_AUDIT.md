# Artifact and package audit

## Inventory

The actual experiment workspace is `outputs/` under the supplied Codex project directory. The absolute path recorded by the prior v3 audit does exist on this machine; the portable project root used here is workspace-relative. There is no `.git` directory in this project folder; Git resolves upward to the machine’s home directory, so that enclosing repository is not reliable project-specific version provenance.

| Artifact | Status | Audit note |
| --- | --- | --- |
| v2 code, configs, reports, logs, CSV results, data manifest, and checkpoints | Found | Preserved under `outputs/v2/`; v2 report labels the earlier split superseded. |
| v3 executed source, scripts, configs, logs, five mask-seed results, completion markers, final report, validation JSON, environment, and ledger | Found | 15 completion markers; 21 GB v3 directory. |
| Three frozen checkpoints | Found | ~570 KB each; v2/v3 copies match audited SHA-256 digests and manifest binding. |
| Corrected manifest | Found | 33,710 rows; 22.9 MB; SHA-256 recorded in reports and verified independently. |
| Source preparation and deduplication audits | Found | Includes all 23 post-preparation model-view removals. |
| Manuscript and bibliography | Missing | No `.tex`, `.bib`, manuscript-named, or paper-named files were found. |
| `outputs/v3_mask_robustness/requirements.txt` | Found but incomplete | Only declares `torch>=2.14,<3`; the aggregate script imports NumPy, which is not declared. No full environment lockfile was found. |
| `reports/INCOMPLETE_EXECUTION_STATUS.md` | Found, historical | States that the earlier checkpoint was 7/15 and explicitly links to the final 15/15 report. It is not a current contradictory status. Earlier validation logs also preserve the pre-resume state. Its original relative links to the final report and validation JSON are malformed; the compact package copy repairs them without changing the preserved v3 source tree. |

## Hashes and portability

All 228 files listed by `reports/ARTIFACT_SHA256.json` were checked: 22,014,896,921 bytes read; no missing files, size mismatches, or SHA-256 mismatches. The ZIP contains 223 entries: it includes the in-tree SHA manifest itself (which is excluded from self-hashing), while the 228-entry manifest also hashes several external v2 files. Both omit bytecode/cache and transient WAL/SHM/temp files. The existing full archive `outputs/BharatDLM_v3_complete_results.zip` is 1.7 GB and its integrity test passed. SHA-256: `66e385c18ce29a1fcddfcaf0e037f8158ff3e59df96c1a734e59d3d9285e1936`.

The original artifact manifest is not portable: it embeds `v3_root` and several external file keys as absolute local paths. `DATA_LEAKAGE_CHECKPOINT_AUDIT.json` and historical logs also contain machine-specific absolute paths. These original records were left unchanged. The compact review package has a new relative-path SHA-256 manifest and sanitized copy of the checkpoint/split binding report.

Largest files in the preserved v3 directory are the 13 GB SQLite ledger, 3.3 GB combined position CSV, and 212 MB combined item CSV. They and all per-cell raw outputs remain untouched in the original v3 tree and full archive. The compact package excludes the SQLite ledger, combined item/position exports, per-cell raw item/position CSVs, per-cell logs, and any test token strings (none are stored). Its tables summarize the run but cannot reconstruct those excluded per-position artifacts. It includes source, frozen checkpoints, corrected manifest, configuration, compact aggregates, validation evidence, audit tests, and instructions; with dependencies and sufficient CPU/disk, the scripts can rerun the benchmark, but the compact archive is not itself the 21 GB raw results archive.

The compact package is at [BharatDLM_review_release.zip](BharatDLM_review_release.zip); its SHA-256 sidecar is adjacent. The original archive remains separately available at `../BharatDLM_v3_complete_results.zip` from this audit folder’s parent outputs directory. No manuscript is packaged because none was present.
