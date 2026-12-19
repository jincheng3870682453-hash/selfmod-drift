# Artifacts

This folder holds the **small, reviewable evidence files** behind the claims in
[`phenomena_log.md`](../phenomena_log.md) and [`experiments_findings.md`](../experiments_findings.md).

- Raw run outputs were written to `experiments/` which is gitignored.
- Large binary snapshots (`*.pt`, ~5 MB) are also excluded.
- The JSON/JSONL/log files kept here are copies of the run outputs that the
  findings cite (metrics, mutation events, diagnostic scans). Nothing here is
  hand-edited.

| Folder | What it is | Key result |
|--------|-----------|------------|
| `e1_bb_s0/` | Bouncing-ball, seed 0 (CPU, 6000 steps) + snapshot diagnostics | val 2.45→0.034, energy drift 2e-7→8.5e-3 (Spearman 0.994) |
| `e1_seed1/`, `e1_seed2/` | Seeds 1 and 2 replication | drift Spearman 0.992 / 0.994 |
| `r1_rsm/` | RSM self-modification, RTX 4060, 8000 steps | 11 proposals, 7 accepted, final val 0.0383 |
| `r1_base/` | Same config, no RSM (cosine lr) | final val 0.0568 |
| `r1_lrctrl/` | Same config, fixed lr = RSM's final lr (7.1e-4) | final val 0.0529 |
| `e1_bb_s0/snapshots/` | `diagnosis.json`, `dt_same_time.json`, `separation.json`, `horizon_crossover_fixed.json` | mechanism of PHY-001 / PHY-002 |
| `*_stdout.log` | Training logs | timing, per-step values |

Note: `horizon_crossover.json` in `e1_bb_s0/snapshots/` is from a **buggy
first version** (targets truncated at 32 frames). Use
`horizon_crossover_fixed.json` instead; the bug is documented in the script.
