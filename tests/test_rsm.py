"""Smoke test for the RSM mechanism (self-modification + safety gate)."""
import sys, os, json, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

import torch
from models.cpt import CausalPhysicsTransformer
from meta.rsm import (VariationSpace, RecursiveSelfModifier, total_params,
                      grow_hidden, global_norm)


def make_model():
    torch.manual_seed(0)
    return CausalPhysicsTransformer(
        obs_dim=4, latent_dim=16, hidden_dim=64,
        encoder_layers=2, decoder_layers=2, hamiltonian_layers=2)


def test_bounds_and_lr():
    m = make_model()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    sp = VariationSpace(lr_min=1e-5, lr_max=2e-2, lr_mult_min=0.25, lr_mult_max=4.0)
    rsm = RecursiveSelfModifier(m, opt, space=sp, seed=0, lr0=1e-3)
    ev, snap = rsm.gate.try_apply(1, 'lr_scale', {'mult': 2.0}, rsm.state)
    assert ev.accepted is None and snap is not None
    assert abs(rsm.opt.param_groups[0]['lr'] - 2e-3) < 1e-12
    ev2, snap2 = rsm.gate.try_apply(2, 'lr_scale', {'mult': 100.0}, rsm.state)
    assert ev2.accepted is False and snap2 is None
    assert abs(rsm.opt.param_groups[0]['lr'] - 2e-3) < 1e-12
    print("bounds_and_lr ok")


def test_weights():
    m = make_model()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    rsm = RecursiveSelfModifier(m, opt, seed=0, lr0=1e-3)
    ev, _ = rsm.gate.try_apply(1, 'weight', {'key': 'energy', 'value': 0.3}, rsm.state)
    assert ev.accepted is None and m.lambdas['energy'] == 0.3
    ev2, _ = rsm.gate.try_apply(2, 'weight', {'key': 'energy', 'value': 99.0}, rsm.state)
    assert ev2.accepted is False
    ev3, _ = rsm.gate.try_apply(3, 'weight', {'key': 'bogus', 'value': 0.3}, rsm.state)
    assert ev3.accepted is False
    print("weights ok")


def test_grow_and_rollback():
    m = make_model()
    p0 = total_params(m)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    rsm = RecursiveSelfModifier(m, opt, seed=0, lr0=1e-3, arms=['grow_hidden'])
    ev, snap = rsm.gate.try_apply(1, 'grow_hidden', {'n': 8, 'est_params': 100}, rsm.state)
    assert ev.accepted is None and snap is not None
    p1 = total_params(m)
    assert p1 > p0, (p0, p1)
    # forward must still work after growth
    x = torch.randn(4, 3, 4)
    z, _ = m.lwm.encode(x[:, 0])
    z1 = m.lwm.dynamics_step(z)
    assert z1.shape == z.shape
    # rollback restores parameter count
    rsm.gate.restore(snap)
    assert total_params(m) == p0, total_params(m)
    z, _ = m.lwm.encode(x[:, 0]); z1 = m.lwm.dynamics_step(z)
    print(f"grow_and_rollback ok ({p0} -> {p1} -> {total_params(m)})")


def test_noise_reset():
    m = make_model()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    rsm = RecursiveSelfModifier(m, opt, seed=0, lr0=1e-3, arms=['noise', 'reset_opt'])
    b = [p.detach().clone() for p in m.parameters()]
    ev, _ = rsm.gate.try_apply(1, 'noise', {'sigma': 1e-3}, rsm.state)
    assert ev.accepted is None
    changed = sum(1 for x, y in zip(b, m.parameters()) if not torch.equal(x, y.detach()))
    assert changed > 0
    ev, _ = rsm.gate.try_apply(2, 'reset_opt', {}, rsm.state)
    assert ev.accepted is None
    print("noise_reset ok, changed params:", changed)


def test_bandit_decisions():
    """Drive maybe_mutate through propose -> accept / reject paths with fake vals."""
    m = make_model()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    sp = VariationSpace(eval_window=2, val_degradation_tol=0.05)
    rsm = RecursiveSelfModifier(m, opt, space=sp, seed=0, lr0=1e-3,
                                arms=['lr_scale'])
    rsm.meta_interval = 1
    es = []
    val = 0.5
    for step in range(1, 30):
        e = rsm.maybe_mutate(step, val)
        if e is not None:
            es.append((e.kind, e.accepted, e.reason))
        # simulate val improving slowly
        val = val * 0.995
    print("decision log sample:", es[:6])
    print("bandit:", rsm.ctl.summary(), "entropy", rsm.ctl.selection_entropy())
    print("bandit_decisions ok")


if __name__ == '__main__':
    test_bounds_and_lr()
    test_weights()
    test_grow_and_rollback()
    test_noise_reset()
    test_bandit_decisions()
    print("ALL RSM SMOKE TESTS PASSED")
