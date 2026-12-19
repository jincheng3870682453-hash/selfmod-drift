# Evidence bundle

This directory contains the small evidence files cited by
[`phenomena_log.md`](../phenomena_log.md) and
[`experiments_findings.md`](../experiments_findings.md).

Raw run outputs were written to `experiments/`, which is gitignored. Large binary
snapshots (`*.pt`) are excluded as well. The JSON, JSONL and log files kept here
are copies of those run outputs. Values were not edited by hand.

| Folder | Contents | Key result |
|---|---|---|
| `e1_bb_s0/` | Bouncing-ball run, seed 0, CPU, 6000 steps, plus snapshot diagnostics | Validation loss 2.45 to 0.034; energy drift 2.0e-7 to 8.51e-3; Spearman 0.994 |
| `e1_seed1/`, `e1_seed2/` | Replication runs for seeds 1 and 2 | Drift Spearman 0.992 and 0.994 |
| `r1_rsm/` | Self-modification run, RTX 4060, 8000 steps | 11 proposals, 7 accepted, final validation loss 0.0383 |
| `r1_base/` | Same configuration without self-modification (cosine learning rate) | Final validation loss 0.0568 |
| `r1_lrctrl/` | Same configuration with fixed learning rate 7.1e-4 | Final validation loss 0.0529 |
| `e1_bb_s0/snapshots/` | `diagnosis.json`, `dt_same_time.json`, `separation.json`, `horizon_crossover_fixed.json` | Mechanism diagnostics for PHY-001 and PHY-002 |
| `logs/` | Training stdout copies | Timing and per-step values |
| `ext_push/` | EXT-001 paired arms: pure self-recursion versus external push, 2 seeds | Identical decisions; pushed arm ends 25-61% worse in validation loss |

Note: `e1_bb_s0/snapshots/horizon_crossover.json` comes from an earlier script
version that truncated targets to 32 frames. Use `horizon_crossover_fixed.json`
instead. The script docstring documents the fix.

`final_test.json` files in `r1_rsm/`, `r1_base/` and `r1_lrctrl/` were extracted
from the final lines of the corresponding stdout logs because weights and logits
were not saved for those runs.