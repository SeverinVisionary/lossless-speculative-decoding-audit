# Do lossless speculative decoders sample from the target?

Harnesses and confirmation records for an audit of speculative-decoding methods that claim exact sampling from the target distribution. Most tests compare the authors' unmodified code with a minimal repair and an autoregressive (AR) control on the same prompts, and condition the test statistic on the step where the suspected fault acts. C4 compares the authors' code with standard speculative decoding instead of a repair, and C3 measures speed.

## Check this release

```bash
./reproduce.sh          # CPU only, a few minutes; needs Python 3.10+ and numpy
```

`reproduce.sh` verifies `SHA256SUMS`, reruns nine exact toy computations against their recorded output, recomputes the confirmation statistics below from the shipped records (from per-trajectory records for C1, C2 and C5, and from per-shard sufficient statistics for C4), and runs `negative_control.sh`, which must reject a tampered record. The integrity anchor is the git commit hash: `SHA256SUMS` lists every other file but not itself. It exits non-zero on any mismatch.

| Job | Method | Statistic | Shipped | Repair | AR or control |
|---|---|---|---|---|---|
| C2 | SpecTr-GBV (K = 3)¹ | top-50 first-token O−E max\|z\| | 140.51 | 0.42 (exact rule, same batch shape) | 0.42 |
| C1 | Sequoia (SpecTree) | adjacent-duplicate Welch z vs AR | 19.11 | 1.24 | — |
| C1 | Sequoia's SpecInfer baseline | adjacent-duplicate Welch z vs AR | 24.43 | 0.73 | — |
| C5 | GLS multi-draft | max\|z\| on all-rejected steps | 7.49 | 2.15 | 1.82 |
| C5 | GLS multi-draft | whole-output PIT max\|z\| | 2.84 | — | — |
| C4 | PEARL | boundary acceptance O−E z | 41.75 | — | 0.34 (standard speculative decoding) |

¹ In C2 the repair and AR arms put every one of 4,200 first tokens on the rank-1 token, so their 0.42 is the floor of this statistic and those two controls carry little power on their own.

## Layout

| Folder | Contents |
|---|---|
| `confirm/c1` … `confirm/c5` | Preregistered confirmation jobs: driver scripts, run logs, summaries, and per-trajectory records where they survive (C1, C2, C5). C3 keeps its sharded per-round records. C4 keeps per-shard analysis files, from which `confirm/c4/merge_shards.py` recomputes the merged result. `confirm/c5/c5_sjdpac.py` is a second C5 driver that was not launched. |
| `w6` … `w11` | Earlier real-model and reference-implementation checks, with their result files (`w10` ships its driver only). |
| `assd`, `cast`, `dgrs`, `dsbd`, `forespark`, `heterovocab`, `hvt`, `lsd`, `specctmc`, `specrl`, `spot`, `tev`, `tppsd`, `traversal`, `treespark`, `vspark` | Exact or small-scale toy computations of each method's stated rule, most with recorded output. Nine reproduce their output byte for byte and are checked by `reproduce.sh`. The others use unseeded sampling or run long. `assd/s4`, `dsbd/s4` and `tppsd` also hold real-checkpoint runs. `assd/s4` runs ASSD's released sampler on its released checkpoint and finds at most 3.1e-8 of the mass on the zeroed mask token, so the per-row TV stays at most 4.6e-9. The `rows_sha256` in its log is of the gzip file written on the runtime. The shipped file is re-compressed, so its decompressed rows match that run but its bytes differ. |
| `pathspec`, `pearl`, `scd`, `sjdpac2`, `spectr_gbv` | Checks that run the authors' released code at a pinned commit. |
| `mde`, `e3a`, `s5` | Minimum detectable effects, sample-size estimates, and fix-cost proxies. |

Script headers name the repository and commit they pin, and the models and datasets they use. Most toy scripts also give the paper's arXiv id. The GPU jobs fetch the authors' code at that commit at run time. This release ships none of the audited repositories' files. Several toy and driver scripts retype short functions from the cited line ranges of the authors' code so that the rule under test can run without the repository (each such script names the file and lines it retypes), and `w8/sjdpac_w8.py` and `confirm/c5/c5_sjdpac.py` reuse 29 text prompts from SJD-PAC's test script. Some audited repositories carry no licence, and these excerpts are included only as the minimum needed to test the stated rule. `pathspec/pathspec_check.py` expects two author files in a pathspec/evidence/ folder, and `sjdpac2` and `s5/sjd_defect2_fix.py` expect one in an external/ folder, each to be fetched at the pinned commit first. `s5/fix_cost.py` runs on its own, and its header mentions a separate SJD-PAC check that is not included.

## What is not here

- The CNN/DailyMail article text used as C1 prompts. `confirm/c1/results/setup.json` records the dataset revision and the SHA-256 of the prompt ids.
- Raw per-trajectory records for C4 and for several earlier jobs. The shipped summaries hold the sufficient statistics.
- Internal planning notes. Script headers, logs and summary records cite them by file name (for example PLAN.md, CONFIRM_PLAN.md, or an amendment number). The paper's appendices describe the preregistration and every amendment. `q38a` in schema and path names is the project's job prefix.
- Run-progress heartbeat files. The final summary.json of each job is the record.
- Some files that run-status notes inside the drivers mention (local result archives, execution logs, notes).
- Model weights. Every model is public and pinned by revision in the scripts.

Scripts marked "AI-prepared" were written with AI assistance under the author's direction and checked by the author's tests.

## Not claimed

The records support the statistics above on the stated models, prompts, temperatures and run sizes. They do not measure every audited method at the scale of its paper, and passing rows hold only within their tested domain (platform, dtype, token window).

## Licence

MIT, see `LICENSE`. Datasets and models keep their own licences.
