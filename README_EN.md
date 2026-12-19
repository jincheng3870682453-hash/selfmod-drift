<p align="center">
  <img src="assets/icon.svg" width="104" height="104" alt="selfmod-drift icon">
</p>

# selfmod-drift

[![CI](https://github.com/jincheng3870682453-hash/selfmod-drift/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jincheng3870682453-hash/selfmod-drift/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/jincheng3870682453-hash/selfmod-drift?sort=semver)](https://github.com/jincheng3870682453-hash/selfmod-drift/releases)
[![License](https://img.shields.io/github/license/jincheng3870682453-hash/selfmod-drift)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
![status](assets/badges/status.svg)
![replication](assets/badges/replication.svg)

[中文](README.md)

Research code and evidence bundle for small Hamiltonian world models. The work examines two questions: whether observation-level prediction accuracy and dynamical conservation improve together, and how a bounded recursive self-modification loop behaves when it edits its own training configuration.

Version 0.1.0 is a research preview. The completed work consists of mechanistic studies and negative results. No new physical law is claimed.

## Results

### Prediction loss falls while energy drift rises

A 58,261-parameter CausalPhysicsTransformer is trained for 6000 steps on bouncing-ball trajectories. The model consists of an encoder, a latent phase space `(q, p)`, a learned symplectic MLP Hamiltonian, a leapfrog integrator and a decoder. Across three random seeds, validation prediction loss decreases throughout training while the relative energy drift of the learned Hamiltonian after 30 open-loop steps increases monotonically.

| Seed | Validation loss (first to last) | 30-step energy drift (first to last) | Spearman(step, drift) |
|---|---|---|---|
| 0 | 2.4496 to 0.0342 | 2.0e-7 to 8.51e-3 | 0.994 |
| 1 | 2.0353 to 0.0222 | 9.2e-6 to 2.33e-3 | 0.992 |
| 2 | 2.2168 to 0.0410 | 4.9e-7 to 8.41e-4 | 0.994 |

Mechanistic diagnostics (`diagnose_drift.py`, `exp_dt_same_time.py`, `exp_separation.py`) attribute the trend to a stiffer learned flow: the largest Hessian eigenvalue increases by 55% and the latent displacement per step increases by 52%, which amplifies the truncation error of fixed-step leapfrog integration. Reducing the integration step by a factor of four lowers the absolute drift about 7-fold; at fixed physical time the late model still drifts about 4 times more than the early model. The learned flow itself therefore becomes more sensitive, and integrator accuracy explains only part of the effect. See PHY-001 in [`phenomena_log.md`](phenomena_log.md) for the full record.

### Long-horizon rollout crossover

Open-loop rollouts of the seed-0 snapshots show that the late model (step 6000) is clearly better than the early model (step 1000) at short horizons and worse from about 60 steps onward.

| Horizon | Step 1000 | Step 6000 | Comparison |
|---|---|---|---|
| 1 | 0.0440 | 0.0023 | 19x better |
| 10 | 0.0539 | 0.0189 | 2.9x better |
| 30 | 0.0829 | 0.0746 | 1.1x better |
| 60 | 0.2931 | 0.3463 | 1.18x worse |
| 120 | 0.6502 | 0.8238 | 1.27x worse |
| 240 | 0.5935 | 0.7573 | 1.28x worse |

The crossover persists when the integration step is halved: at h=240 the late model is 1.23x worse. The crossover location currently comes from a snapshot-level comparison for seed 0 and needs multi-seed confirmation. See PHY-002.

### Bounded self-modification pilot

`src/meta/rsm.py` implements a training loop that modifies itself. A UCB1 controller selects mutations from a whitelist: learning-rate scaling, loss-weight adjustment, hidden-layer growth, parameter noise and optimizer-state reset. Every proposal first passes a bounds check and is then accepted or rolled back based on validation loss over an observation window.

The comparison below uses 8000 steps on an RTX 4060 with hidden size 256, latent size 32, batch size 128 and weight decay 0.01.

| Metric | RSM | No RSM (cosine learning rate) | Fixed learning rate 7.1e-4 |
|---|---|---|---|
| Final validation loss | 0.0383 | 0.0568 | 0.0529 |
| Final test loss | 0.0286 | 0.0474 | 0.0486 |
| Final training loss | 0.0174 | 0.0065 | 0.0329 |
| Generalization gap (val - train) | 0.0209 | 0.0503 | 0.0200 |

There were 11 proposals: 7 accepted, 3 rolled back and 1 still in its observation window at the end of training. Accepted changes include three learning-rate reductions, two hidden-layer growth steps of 4 units each (4440 parameters net) and loss-weight adjustments. Rolled-back changes include a parameter-noise proposal that raised validation loss by 121% and a reduction of the dynamics-loss weight.

This comparison uses a single random seed. Welch tests on the last 10 evaluation points give p = 0.32 for RSM versus the no-RSM baseline and p = 0.057 versus the fixed-learning-rate control. Neither is significant, and the fixed-learning-rate control explains part of the improvement. The experiment is reported as an engineering pilot only.

The verdict criterion is also structurally weak. The safety gate scores a mutation only by short-window validation loss and does not check energy drift or long-horizon error. The loop accepted a proposal that lowered the dynamics-loss weight. Mutation selection and final reporting share the same validation set. Together with the tendency in PHY-001/002 for the model to compress its internal time scale under a short-horizon objective, self-modification may amplify that shortcut. A reliable gate would need hard conservation and long-horizon criteria plus a meta-validation split independent of the reported evaluation set.

### External factor push versus pure self-recursion (EXT-001)

The two arms differ only by the external push: identical random seed, architecture and mutation whitelist, while the `pushed` arm replaces the whole training distribution at step 200 with bouncier balls (restitution 0.45-0.65 versus 0.70-0.95). The validation set is left untouched, so validation loss stays a comparable yardstick in both arms. The scale is small: 400 steps, 16,853 to 17,457 parameters, 48/24/24 trajectories.

| Seed | Arm | Growth proposals / accepted | Growth units | Event sequence | Final val | Final test |
|---|---|---|---|---|---|---|
| 0 | Pure self-recursion | 1 / 1 | 4 | grow_hidden (accept) -> lr_scale (accept) | 0.0552 | 0.0460 |
| 0 | With external push | 1 / 1 | 4 | grow_hidden (accept) -> lr_scale (accept) | 0.0690 | 0.0687 |
| 1 | Pure self-recursion | 1 / 1 | 4 | grow_hidden (accept) -> lr_scale (rollback) | 0.0542 | 0.0547 |
| 1 | With external push | 1 / 1 | 4 | grow_hidden (accept) -> lr_scale (rollback) | 0.0871 | 0.0896 |

Two observations:

1. **The recursive loop is blind to the external push.** Across the four runs the action sequence, the verdicts, the bandit pull counts and the selection entropy (0.431 in all four) match item by item. The push arrives, and the loop adds no growth, adjusts no loss weight and switches no action; it keeps executing its original plan.
2. **The push does change the outcome, and for the worse.** At the same seed the pushed arm ends with 25% (seed 0) and 61% (seed 1) higher validation loss, and 49% and 64% higher test loss. The model degraded on the original distribution, and the self-modification mechanism did not compensate in any way.

Honest limits: each run contains only two events and one growth proposal, so the statistical power is weak; this is "no behaviour difference observed", not "no behaviour difference proven". The push lands on step 200, which is exactly when the growth proposal (raised at step 50, three meta-step observation window) is judged, so that window sits almost entirely before the push; testing whether a push can change a verdict requires placing the push inside the window. The scale is far below `r1_rsm` (227k parameters, 8000 steps) and cannot be extrapolated to it. Two random seeds only.

### Negative results and corrections

- No grokking transition was observed in 6000 steps. Validation loss decreased smoothly for all three seeds, with no plateau followed by a sudden drop.
- The PHY-001, PHY-003 and PHY-004 PASS flags in the early `experiments/quick` report came from structural hard-coding and criterion artifacts (for example, symplectic volume is guaranteed by construction). They are retracted; the explanation is retained in `phenomena_log.md`.

## Installation

Requirements: Python 3.10 or newer, PyTorch 2.0 or newer, NumPy 1.24 or newer.

```bash
python -m pip install --upgrade pip

# CPU PyTorch
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

# Or a CUDA build matching the local driver, for example CUDA 12.6
# python -m pip install torch --index-url https://download.pytorch.org/whl/cu126

python -m pip install .
```

For development, install in editable mode without resolving dependencies again:

```bash
python -m pip install -e . --no-deps
```

The distribution name is `selfmod-drift` and the import name is `selfmod_drift`:

```python
from selfmod_drift.models.cpt import CausalPhysicsTransformer
from selfmod_drift.meta.rsm import RecursiveSelfModifier
```

The training scripts in the repository root add `src/` to `sys.path` at runtime, so they can run directly from a source checkout without installation. Wheels and source distributions for each version are attached to [Releases](https://github.com/jincheng3870682453-hash/selfmod-drift/releases).

## Reproduce

Run all commands from the repository root.

```bash
# PHY-001 / PHY-002: bouncing-ball training and snapshot diagnostics
python run_grokking.py --tag e1_bb_s0 --seed 0 --steps 6000 --n_train 120 --eval_every 200 --snapshot_every 1000
python exp_dt_same_time.py
python exp_separation.py
python exp_horizon_crossover.py --dir experiments/e1_bb_s0/snapshots

# EXT-001: pure self-recursion versus external push (400 steps, about 1 minute on CPU)
python exp_external_push.py --steps 400 --seeds 0,1 --arms self,pushed --shift_step 200 --device cpu --out artifacts/ext_push

# RSM comparison: 8000 steps, three configurations
python run_rsm.py --tag r1_rsm --device cuda --steps 8000 --meta_interval 150 --eval_window 4 \
  --eval_every 300 --hidden_dim 256 --latent_dim 32 --batch_size 128 --weight_decay 0.01
python run_rsm.py --tag r1_base --device cuda --steps 8000 --eval_every 300 \
  --hidden_dim 256 --latent_dim 32 --batch_size 128 --weight_decay 0.01 --no_rsm
python run_rsm.py --tag r1_lrctrl --device cuda --steps 8000 --eval_every 300 \
  --hidden_dim 256 --latent_dim 32 --batch_size 128 --weight_decay 0.01 --no_rsm \
  --constant_lr --lr 0.00071

# Smoke tests
python tests/test_rsm.py
```

Run outputs are written to `experiments/<tag>/`, which is gitignored. Small evidence files (metrics, events, diagnostic JSON and logs) are copied from run outputs into `artifacts/` and committed with the repository.

## Repository layout

- `src/models/cpt.py`: CausalPhysicsTransformer, symplectic MLP Hamiltonian, leapfrog integrator
- `src/meta/rsm.py`: VariationSpace, SafetyGate, MetaController, RecursiveSelfModifier
- `src/data/physics_datasets.py`: BouncingBall, PlanetaryOrbit, DoublePendulum and SpringMass simulators
- `src/training/trainer.py`: training loop
- `run_grokking.py`: E1 bouncing-ball experiment (PHY-001/002)
- `run_rsm.py`: RSM comparison experiment (supports `--no_rsm`, `--constant_lr`)
- `run_experiment.py`: general multi-system experiment entry point
- `diagnose_drift.py`, `exp_dt_same_time.py`, `exp_separation.py`, `exp_horizon_crossover.py`: drift-mechanism and rollout diagnostics
- `exp_external_push.py`: paired comparison of pure self-recursion against the same loop under an external distribution shift (EXT-001)
- `tests/test_rsm.py`: RSM smoke tests
- `artifacts/`: evidence files cited by the write-up
- `assets/`: icon and badges

## Documentation

- [`phenomena_log.md`](phenomena_log.md): research log with measured phenomena, mechanistic results and negative results (Chinese)
- [`experiments_findings.md`](experiments_findings.md): numeric reference tables (Chinese)
- [`artifacts/README.md`](artifacts/README.md): evidence file index
- [`CHANGELOG.md`](CHANGELOG.md): release history
- [`CITATION.cff`](CITATION.cff): citation metadata

## Scope and limitations

- The RSM comparison uses one random seed and is not statistically significant. The three-seed replication in PHY-001 covers the bouncing-ball system and the current architecture only; it does not directly generalize to other systems.
- The PHY-002 crossover location comes from snapshot-level comparison for seed 0 only. Finer snapshots and multiple seeds are needed to locate it precisely.
- `diagnose_drift.py` and `exp_separation.py` use a separate probe set with its own normalization. Absolute drift values differ from the training-time metric by a constant factor; signs and trends agree.
- The first version of `exp_horizon_crossover.py` truncated targets at 32 frames. The corrected result is stored in `horizon_crossover_fixed.json`; the note is retained in the script and the evidence index.
- EXT-001 uses two random seeds with two events per run, and the external push lands on a verdict boundary. Its conclusion is limited to “no behaviour difference observed” and does not extrapolate to the scale of `r1_rsm`.

## Citation and license

Citation metadata is in [`CITATION.cff`](CITATION.cff). This project is released under the [MIT License](LICENSE).