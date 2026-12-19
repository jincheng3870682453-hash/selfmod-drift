# selfmod-drift

Small physics models that learn the next state better while conserving energy worse —
and a bounded self-modification loop that edits the model during training.

This repository is a **negative/mechanistic result**, not a claim of discovering a physical law.
Full write-up: [`phenomena_log.md`](phenomena_log.md) (Chinese) · numbers: [`experiments_findings.md`](experiments_findings.md) (Chinese) · evidence files: [`artifacts/`](artifacts/).

## What we found

### 1. Prediction–conservation separation (3/3 seeds)
On a bouncing-ball dataset, a 58k-parameter CausalPhysicsTransformer
(encoder → latent `(q,p)` → learned Hamiltonian H → leapfrog → decoder) is trained for 6000 steps.

| seed | val loss first → last | learned-H 30-step energy drift | Spearman(step, drift) |
|------|------|------|------|
| 0 | 2.45 → 0.034 | 2.0e-7 → 8.5e-3 | 0.994 |
| 1 | 2.04 → 0.022 | 9.2e-6 → 2.3e-3 | 0.992 |
| 2 | 2.22 → 0.041 | 4.9e-7 → 8.4e-4 | 0.994 |

The model gets better at predicting and *worse* at respecting its own conserved quantity.
Mechanism (`diagnose_drift.py`, `exp_dt_same_time.py`): training shrinks the internal time scale
(Hessian max eigenvalue +55%, latent step size +52%), so fixed-step leapfrog truncation error grows.
Reducing dt by 4x lowers absolute drift 7x but the late model still drifts 4x more than the early one —
the learned flow itself becomes stiffer, not just the integrator.

### 2. Horizon crossover (seed 0 snapshots)
Long open-loop rollouts: the late model is much better at short horizons and worse at long ones.

| horizon | step 1000 | step 6000 |
|------|------|------|
| 1 | 0.0440 | 0.0023 (19x better) |
| 30 | 0.0829 | 0.0746 |
| 120 | 0.6502 | 0.8238 (1.27x worse) |
| 240 | 0.5935 | 0.7573 (1.28x worse) |

### 3. Bounded self-modification (one seed, not significant)
`src/meta/rsm.py`: a UCB1 meta-controller proposes whitelisted mutations
(`lr_scale`, loss `weight`, `grow_hidden`, `noise`, `reset_opt`), all bounded by
`VariationSpace`; every proposal is snapshotted and rolled back if validation loss
degrades >5% over 4 meta steps; 6 consecutive rejects trip a breaker.

8000 steps on an RTX 4060, hidden 256, latent 32:

| | RSM | no RSM (cosine lr) | fixed lr = RSM's final lr |
|------|------|------|------|
| final val | **0.0383** | 0.0568 | 0.0529 |
| final test | **0.0286** | 0.0474 | 0.0486 |
| val−train gap | 0.0209 | 0.0503 | 0.0200 |

11 proposals: 7 accepted, 3 rolled back (incl. a parameter-noise proposal that degraded
val by 121%), 1 pending. **Single seed; Welch tests on the last 10 eval points are not
significant (p=0.32 vs base, p=0.057 vs fixed-lr).** The fixed-lr control explains part
of the gain. Do not read this as "the model discovered physics".

### Negative results
- **No grokking / phase transition** in 6000 steps (3 seeds): val loss decreases smoothly.
- Early `experiments/quick` PASS flags were structural artifacts (symplectic volume is
  hard-coded by construction); discarded.

### Caveat: self-modification is structurally suspect here
The very mechanism is part of the problem. In this setup the safety gate scores a mutation
**only by short-window validation loss** — physical invariants (energy drift, long-horizon
rollouts) are never in the objective. The loop literally accepted a proposal that lowered the
dynamics-loss weight, and it picked lr/mutations by looking at the same validation set it is
later evaluated on. PHY-001/002 show the base model already takes the shortcut of "internal
time-scale compression" under a short-horizon objective; giving it the right to edit itself
under the same objective amplifies that shortcut rather than correcting it. A trustworthy gate
would need hard conservation/long-horizon criteria in the verdict and a meta-validation split
separate from reporting. Treat the RSM numbers as an engineering pilot, not evidence that
self-modification helps.

## Repository layout

```
src/models/cpt.py            CausalPhysicsTransformer, SymplecticMLP Hamiltonian, leapfrog
src/meta/rsm.py              VariationSpace, SafetyGate, MetaController, RecursiveSelfModifier
src/data/physics_datasets.py BouncingBall / PlanetaryOrbit / DoublePendulum / SpringMass
src/training/trainer.py      training loop
run_grokking.py              E1 bouncing-ball experiment (PHY-001/002)
run_rsm.py                   RSM self-modification experiment (+ --no_rsm, --constant_lr)
diagnose_drift.py            drift vs latent norm / Hessian / dt scan
exp_dt_same_time.py          dt-scaling at fixed physical time
exp_separation.py            accumulation mode + short-horizon crossover scan
exp_horizon_crossover.py     open-loop rollout curves per snapshot
tests/test_rsm.py            smoke tests (5/5)
artifacts/                   small evidence JSON/JSONL/logs cited by the write-up
```

`experiments/` (raw runs, `*.pt` snapshots) is gitignored; the small files needed to
reproduce the tables are in `artifacts/`.

## Reproduce

CPU works as-is. For CUDA, install a matching PyTorch build and pass `--device cuda`.

```powershell
# PHY-001 / PHY-002 (bouncing ball, 6000 steps, ~13 min CPU)
python run_grokking.py --tag e1_bb_s0 --seed 0 --steps 6000 --n_train 120 --eval_every 200 --snapshot_every 1000
python exp_dt_same_time.py
python exp_separation.py
python exp_horizon_crossover.py --dir experiments/e1_bb_s0/snapshots

# RSM vs no-RSM vs fixed-lr (8000 steps, RTX 4060 ~30 min each)
python run_rsm.py --tag r1_rsm --device cuda --steps 8000 --meta_interval 150 --eval_window 4 \
  --eval_every 300 --hidden_dim 256 --latent_dim 32 --batch_size 128 --weight_decay 0.01
python run_rsm.py --tag r1_base --device cuda --steps 8000 --eval_every 300 \
  --hidden_dim 256 --latent_dim 32 --batch_size 128 --weight_decay 0.01 --no_rsm
python run_rsm.py --tag r1_lrctrl --device cuda --steps 8000 --eval_every 300 \
  --hidden_dim 256 --latent_dim 32 --batch_size 128 --weight_decay 0.01 --no_rsm \
  --constant_lr --lr 0.00071

# smoke tests (no pytest required)
python -c "import importlib.util as u; s=u.spec_from_file_location('t','tests/test_rsm.py'); m=u.module_from_spec(s); s.loader.exec_module(m); [getattr(m,n)() for n in dir(m) if n.startswith('test_')]; print('ok')"
```

## Status / limitations
- Single seed for the RSM comparison; seeds 1–2 exist only for PHY-001/002.
- `diagnose_drift.py` and `exp_separation.py` use a fresh probe set with its own normalization,
  so absolute drift values differ from the training-time metric by a constant factor; signs and
  trends are the same.
- `exp_horizon_crossover.py` first version had a bug (targets truncated to 32 frames); the fixed
  result is `horizon_crossover_fixed.json` and the bug is documented in the script docstring.
