# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project adheres to [Semantic Versioning](https://semver.org/).

## [0.1.2] - 2026-12-20

Fixes the source distribution of 0.1.1 for Python 3.10 and adds a CI guard.

### Fixed
- `exp_external_push.py` used a multi-line f-string expression, which is a
  syntax error before Python 3.12 (PEP 701). The script now parses on Python
  3.10, so the source distribution works on every supported interpreter.

### Added
- `check_py310_grammar.py`: parses every tracked source file with the Python 3.10
  feature version and fails with a file list when something is not valid on
  3.10. The CI workflow runs it before byte-compiling the sources.

## [0.1.1] - 2026-12-20

External-factor experiment (EXT-001) and metadata refresh.

### Added
- `exp_external_push.py`: paired comparison of pure self-recursion against the
  same recursive loop under an external distribution shift. Both arms share the
  seed, architecture, mutation whitelist and validation set; only the training
  distribution changes in the pushed arm.
- Evidence bundle under `artifacts/ext_push/` for both arms and two seeds,
  including event logs, metric curves and per-run summaries.

### Findings
- EXT-001: with and without the external push the loop produced identical
  action sequences, identical verdicts and identical bandit statistics
  (selection entropy 0.431 in all four runs). The push changed the outcome
  only: final validation loss 25% and 61% higher, final test loss 49% and 64%
  higher at the same seed. The mechanism did not compensate.
- Caveats recorded in `phenomena_log.md`: two events per run, the push landed on
  a verdict boundary, small scale (400 steps, 16.9k parameters), two seeds.

### Changed
- Version bumped to 0.1.1 in the package metadata and the citation file.

## [0.1.0] - 2026-12-20

Initial public release. Research preview; not peer reviewed.

### Added
- `CausalPhysicsTransformer`: encoder to latent `(q, p)`, learned Hamiltonian,
  leapfrog integration, decoder.
- Simulators for bouncing-ball, planetary-orbit, double-pendulum and
  spring-mass systems.
- Bounded recursive self-modification loop (`src/meta/rsm.py`) with a mutation
  whitelist, parameter bounds, validation-window rollback and UCB1 arm
  selection.
- Training and diagnostic entry points: `run_grokking.py`, `run_rsm.py`,
  `run_experiment.py`, `diagnose_drift.py`, `exp_dt_same_time.py`,
  `exp_separation.py`, `exp_horizon_crossover.py`.
- RSM smoke tests under `tests/test_rsm.py`.
- Evidence bundle under `artifacts/` covering the bouncing-ball runs (seeds
  0-2) and the three RSM comparison runs.
- Packaging metadata, CI workflow, tagged release workflow and citation file.

### Findings recorded in this release
- PHY-001: across three seeds, validation loss falls while 30-step open-loop
  energy drift rises monotonically (Spearman 0.992-0.994). The learned flow
  becomes stiffer and fixed-step leapfrog truncation error grows.
- PHY-002: the late seed-0 model is better at short horizons and worse from
  roughly 60 steps onward (single-seed snapshot comparison).
- Negative results: no grokking transition in 6000 steps across three seeds;
  the early `experiments/quick` PASS flags were artifacts and are retracted.
- RSM pilot: 11 proposals, 7 accepted, 3 rolled back, 1 pending at end of run.
  Final validation loss 0.0383 versus 0.0568 for the cosine baseline and
  0.0529 for the fixed-learning-rate control. Single seed; Welch tests on the
  last 10 evaluation points are not significant (p = 0.32 and p = 0.057).

[0.1.2]: https://github.com/jincheng3870682453-hash/selfmod-drift/releases/tag/v0.1.2
[0.1.1]: https://github.com/jincheng3870682453-hash/selfmod-drift/releases/tag/v0.1.1
[0.1.0]: https://github.com/jincheng3870682453-hash/selfmod-drift/releases/tag/v0.1.0