# Do lossless speculative decoders sample from the target?

Harnesses and confirmation records for an audit of speculative-decoding methods that claim exact sampling from the target distribution. Most tests compare the authors' unmodified code with a minimal repair and an autoregressive (AR) control on the same prompts, and condition the test statistic on the step where the suspected fault acts. C4 compares the authors' code with standard speculative decoding instead of a repair, and C3 measures speed.

## Check this release

```bash
./reproduce.sh          # CPU only, a few minutes; needs Python 3.10+ with numpy and scipy
```

`reproduce.sh` verifies `SHA256SUMS`, reruns nine exact toy computations against their recorded output, recomputes the confirmation statistics below from the shipped records (from per-trajectory records for C1, C2, C2b to C2d and C5, and from per-shard sufficient statistics for C4), reruns the exact-tail scripts in `stats/` against their recorded output, and runs `negative_control.sh`, which must reject a tampered record. The integrity anchor is the git commit hash: `SHA256SUMS` lists every other file but not itself. It exits non-zero on any mismatch.

| Job | Method | Statistic | Shipped | Repair or other arm | AR or control |
|---|---|---|---|---|---|
| C2 | SpecTr-GBV (K = 3)¹ | top-50 first-token O−E max\|z\| | 140.51 | 0.42 (exact rule, same batch shape) | 0.42 |
| C2b | SpecTr-GBV follow-up, 2,100 per arm | same statistic | 135.38 | 163.62 (float64 logits), 149.50 (Eq. 4 residual) | — |
| C2c | SpecTr-GBV follow-up, 2,100 per arm | same statistic | 184.81 | 156.56 (stated rule at the first token, a partial patch²) | — |
| C2d | SpecTr-GBV follow-up, 1,050 per arm | same statistic | 134.07 | 89.48 (float64 masses and logits) | — |
| C1 | Sequoia (SpecTree) | adjacent-duplicate Welch z vs AR | 19.11 | 1.24 | — |
| C1 | Sequoia's SpecInfer baseline | adjacent-duplicate Welch z vs AR | 24.43 | 0.73 | — |
| C5 | GLS multi-draft | max\|z\| on all-rejected steps | 7.49 | 2.15 | 1.82 |
| C5 | GLS multi-draft | whole-output PIT max\|z\| | 2.84 | — | — |
| C4 | PEARL | boundary acceptance O−E z | 41.75 | — | 0.34 (standard speculative decoding) |

¹ In C2 the repair and AR arms put every one of 4,200 first tokens on the rank-1 token, so their 0.42 is the floor of this statistic and those two controls carry little power on their own. C2b to C2d were chosen after C2's outcome, each with its plan committed before launch, and every arm in them departs. `stats/c2b_attr.out`, `stats/c2c_trace.out` and `stats/c2d_f64.out` give the off-top counts with exact Poisson tails (77, 105 and 42 off-top first tokens for the shipped arm against about 0.3, 0.3 and 0.2 expected). The plans' decision rules gave "neither precision nor residual formula" for C2b, "stated rule departs (locus R)" for C2c and "not precision" for C2d.

² The C2c plan calls this arm the paper's stated rule at the first token, on the argument that Algorithm 3's line 6 cannot act there. The paper calls it a partial patch because it applies Equation 4's residual and the rejected-set check of Algorithm 1 (lines 12 and 15, on the full block only) and leaves Algorithm 3's line 6 unchanged.

## Layout

| Folder | Contents |
|---|---|
| `confirm/c1` … `confirm/c5`, `confirm/c2b` … `confirm/c2d` | Preregistered confirmation jobs C1 to C5, and the follow-ups C2b to C2d chosen after C2's outcome: driver scripts, run logs, summaries, and per-trajectory records where they survive (C1, C2, C5). C3 keeps its sharded per-round records. C4 keeps per-shard analysis files, from which `confirm/c4/merge_shards.py` recomputes the merged result. `confirm/c5/c5_sjdpac.py` is a second C5 driver that was not launched. |
| `w6` … `w11` | Earlier real-model and reference-implementation checks, with their result files (`w10` ships its driver only). |
| `assd`, `cast`, `dgrs`, `dsbd`, `forespark`, `heterovocab`, `hvt`, `lsd`, `specctmc`, `specrl`, `spot`, `tev`, `tppsd`, `traversal`, `treespark`, `vspark` | Exact or small-scale toy computations of each method's stated rule, most with recorded output. Nine reproduce their output byte for byte and are checked by `reproduce.sh`. The others use unseeded sampling or run long. `assd/s4`, `dsbd/s4` and `tppsd` also hold real-checkpoint runs. `assd/s4` runs ASSD's released sampler on its released checkpoint and finds at most 3.1e-8 of the mass on the zeroed mask token, so the per-row TV stays at most 4.6e-9. The `rows_sha256` in its log is of the gzip file written on the runtime. The shipped file is re-compressed, so its decompressed rows match that run but its bytes differ. |
| `pathspec`, `pearl`, `scd`, `sjdpac2`, `spectr_gbv` | Checks that run the authors' released code at a pinned commit. |
| `stats` | Exact Poisson tails and Fisher tests for C2b to C2d, the C5 trajectory-level and exact-tail tests, the DSBD two-sample test, each with its recorded output. `stats/gbv_pin_check.py` (needs torch, not run by `reproduce.sh`) loads SpecTr-GBV's released cache code under the repository's own pins (Python 3.11, torch 2.1.2, transformers 4.45.2) on a tiny random model, and its output records the crash. |
| `plans` | The confirmation plans as committed before each launch (see Plans below). |
| `mde`, `e3a`, `s5` | Minimum detectable effects, sample-size estimates, and fix-cost proxies. |

Script headers name the repository and commit they pin, and the models and datasets they use. Most toy scripts also give the paper's arXiv id. The GPU jobs fetch the authors' code at that commit at run time. This release ships none of the audited repositories' files. Several toy and driver scripts retype short functions from the cited line ranges of the authors' code so that the rule under test can run without the repository (each such script names the file and lines it retypes), and `w8/sjdpac_w8.py` and `confirm/c5/c5_sjdpac.py` reuse 29 text prompts from SJD-PAC's test script. Some audited repositories carry no licence, and these excerpts are included only as the minimum needed to test the stated rule. `pathspec/pathspec_check.py` expects two author files in a pathspec/evidence/ folder, and `sjdpac2` and `s5/sjd_defect2_fix.py` expect one in an external/ folder, each to be fetched at the pinned commit first. `spot/e2e_generate.py`, `spot/s4_pinned.py` and `stats/gbv_pin_check.py` take the fetched repository folder as their first argument. `s5/fix_cost.py` runs on its own, and its header mentions a separate SJD-PAC check that is not included.

## Plans

Each confirmation job's plan was committed to the author's private working repository before the job was launched. `plans/` holds those files with reviewer and tooling names and local paths redacted, each cut marked `[redacted: ...]` and each path replaced by a placeholder such as `<runtime>`. Each `plans/<job>_plan.txt` was the README.md of `confirm/<job>` in that repository, so a driver or script that cites "README.md in this folder" means the plan, and its other internal notes (for example ISOLATE.md) are not shipped. `plans/c5_plan.txt` is the plan as first committed, with N = 6,000 per arm. C5 ran at 3,000 under amendment C5-a, made before launch and listed in the paper's supplement. The table gives the private commit, its time, the time of the first commit that holds results, and the SHA-256 of the unredacted plan, so anyone given an unredacted plan can check it against this release. The commit times are the author's own record and are not independently timestamped, and the plans became public together with their results, so the hashes bind the plan text only from this release on. They cannot show by themselves that a redacted plan differs from its original only at the marked cuts, or when the original was written. The order is also visible inside the records, since the C2c plan quotes C2b's results and the C2d plan quotes C2c's.

| Plan | Commit | Committed | First results | SHA-256 of the unredacted plan |
|---|---|---|---|---|
| C1 | d901572803ba963897056676dec86ada7e8befae | 2026-11-24 12:29 PST | 2026-11-24 17:43 PST | 62567283b41f7d1d0f060689cbb122ff84819733b36523e0fde99f70b8c6fb19 |
| C2 | fac82ecfc570ceae7e3ececdf42641308f1f6e5d | 2026-11-24 12:39 PST | 2026-11-24 16:18 PST | 5cda37a6c3c375c1f60a64ed8188bfb5272c48f19009a26ccc1ceced258ed8e3 |
| C3, C4 | 87f076c5485d8a1e2f030ebb20ed34fee4774b7f | 2026-11-24 12:47 PST | — | C3 1322d4e17b174d7c4442b0813d7ac121673ed0291f6632315b9a1156ac47e711, C4 bcccbdc399232faa5fcea1bb88ad2dcc58694c5952591571ef8bc627ddc66549 |
| C5 | d2612cdb85888ba28ea4558e50a38e74e55fd75d | 2026-11-24 12:58 PST | 2026-11-24 20:47 PST | 96f800b8d48fae3ca4fbc178915872eddb4ce917fb157b498cd78c69aa0cd8fb |
| C2b | 6262c39443b7cbfc018ed784db98bb83e17dd67c | 2026-12-16 08:48 PST | 2026-12-16 10:36 PST | b96b8f19a55804978529928284b3cb32fb07074ffabb17fc9732d3f34d914253 |
| C2c | a27b88f9282d4e83468752fdcb9b1f09a087f925 | 2026-12-16 10:53 PST | 2026-12-16 11:38 PST | 0761805ee8b2189e05ecee9dfe958c98ba0fa8f180aee21cb695be5c73ee4972 |
| C2d | 7ebeb86b430afaa80b18bbac41158bbeea5d5876 | 2026-12-16 11:38 PST | 2026-12-16 12:04 PST | 8b9a925947b393991aac2e2300abbb311a4f6d68d544357f50ab3296ed7d5332 |

C3 and C4 ran as sharded CPU jobs, and their results came in later commits. The plans cite internal notes (for example CONFIRM_PLAN.md) and a Colab monitor script that are not shipped.

## What is not here

- The CNN/DailyMail article text used as C1 prompts. `confirm/c1/results/setup.json` records the dataset revision and the SHA-256 of the prompt ids.
- Raw per-trajectory records for C4 and for several earlier jobs. The shipped summaries hold the sufficient statistics.
- Internal planning notes other than the confirmation plans in `plans/`. Script headers, logs and summary records cite them by file name (for example PLAN.md, CONFIRM_PLAN.md, or an amendment number). The paper's appendices describe the preregistration and every amendment. `q38a` in schema and path names is the project's job prefix.
- Run-progress heartbeat files. The final summary.json of each job is the record.
- Some files that run-status notes inside the drivers mention (local result archives, execution logs, notes).
- Model weights. Every model is public and pinned by revision in the scripts.

Scripts marked "AI-prepared" were written with AI assistance under the author's direction and checked by the author's tests.

## Not claimed

The records support the statistics above on the stated models, prompts, temperatures and run sizes. They do not measure every audited method at the scale of its paper, and passing rows hold only within their tested domain (platform, dtype, token window).

## Licence

MIT, see `LICENSE`. Datasets and models keep their own licences.
