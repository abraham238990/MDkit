import json

import numpy as np
import pytest

from mdkit import (
    CompositePotential,
    HarmonicBond,
    IdealGas,
    LennardJones,
    ParticleSystem,
    SimulationEngine,
    Topology,
    VelocityVerlet,
)
from mdkit.io.trajectory import save_result


def three_beads(r12=0.9, r23=0.9, box=12.0):
    pos = np.array([[5.0, 5.0, 5.0], [5.0 + r12, 5.0, 5.0], [5.0 + r12 + r23, 5.0, 5.0]])
    topo = Topology.chain(3, k=10.0, r0=1.0)
    return ParticleSystem(pos, np.zeros((3, 3)), np.ones(3), box, topology=topo)


# ------------------------------------------------------------------ composition


def test_composite_is_the_sum_of_its_components():
    s = ParticleSystem.chains(4, 8, 0.8, 1.0, k=30.0, r0=1.0, seed=2)
    s.positions += np.random.default_rng(1).normal(0, 0.05, s.positions.shape)
    s.wrap()
    lj, hb = LennardJones(cutoff=1.9), HarmonicBond()
    total = (lj + hb).compute(s)
    a, b = lj.compute(s), hb.compute(s)
    assert total.energy == pytest.approx(a.energy + b.energy)
    assert total.virial == pytest.approx(a.virial + b.virial)
    assert np.allclose(total.forces, a.forces + b.forces)
    breakdown = (lj + hb).energy_breakdown(s)
    assert breakdown["LennardJones"] == pytest.approx(a.energy)
    assert breakdown["HarmonicBond"] == pytest.approx(b.energy)


def test_composite_flattens_and_validates():
    a, b, c = LennardJones(), HarmonicBond(), IdealGas()
    combo = (a + b) + c
    assert isinstance(combo, CompositePotential) and combo.components == [a, b, c]
    assert repr(a + b) == "LennardJones + HarmonicBond"
    with pytest.raises(TypeError):
        CompositePotential(a, "not a potential")
    with pytest.raises(ValueError):
        CompositePotential()
    with pytest.raises(TypeError):
        a + 3
    names = (HarmonicBond() + HarmonicBond()).energy_breakdown(three_beads())
    assert set(names) == {"HarmonicBond", "HarmonicBond#2"}


def test_composite_max_frequency_uses_the_stiffest_component():
    s = three_beads()
    assert (LennardJones() + HarmonicBond()).max_frequency(s) == HarmonicBond().max_frequency(s)
    assert (LennardJones() + IdealGas()).max_frequency(s) is None


# -------------------------------------------------------- LJ with bonded exclusions


def test_bonded_pairs_are_excluded_from_lennard_jones_by_default():
    s = three_beads(r12=0.9, r23=0.9)  # 1-2 at 0.9, 1-3 at 1.8 (inside the cutoff)
    lj = LennardJones(cutoff=2.5, shift=False)
    e = lj.pair_energy
    assert lj.compute(s).energy == pytest.approx(float(e(1.8)))  # only the 1-3 pair
    assert LennardJones(cutoff=2.5, shift=False, exclude_bonded=False).compute(s).energy == (
        pytest.approx(float(2 * e(0.9) + e(1.8)))
    )
    assert LennardJones(cutoff=2.5, shift=False, exclusion_depth=2).compute(
        s
    ).energy == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):
        LennardJones(exclusion_depth=0)


def test_lennard_jones_is_unchanged_without_bonds():
    s = ParticleSystem.lattice(6, 0.8, 1.0, seed=3)
    s.positions += np.random.default_rng(3).normal(0, 0.05, s.positions.shape)
    s.wrap()
    base = LennardJones(cutoff=2.5, exclude_bonded=False).compute(s)
    for variant in (LennardJones(cutoff=2.5), LennardJones(cutoff=2.5, exclusion_depth=3)):
        res = variant.compute(s)
        assert res.energy == base.energy and np.array_equal(res.forces, base.forces)
    s.topology = Topology()  # an empty topology excludes nothing either
    assert LennardJones(cutoff=2.5).compute(s).energy == base.energy


@pytest.mark.parametrize("depth", [1, 2])
def test_neighbor_list_matches_full_evaluation_with_exclusions(depth):
    s = ParticleSystem.chains(6, 6, 0.8, 1.0, k=30.0, r0=1.0, seed=4)
    s.positions += np.random.default_rng(4).normal(0, 0.05, s.positions.shape)
    s.wrap()
    full = LennardJones(cutoff=2.5, exclusion_depth=depth).compute(s)
    fast = LennardJones(cutoff=2.5, neighbor_skin=0.3, exclusion_depth=depth).compute(s)
    assert fast.energy == pytest.approx(full.energy, rel=1e-12)
    assert np.allclose(fast.forces, full.forces, atol=1e-10)
    assert fast.virial == pytest.approx(full.virial, rel=1e-10)


def test_bonded_trajectory_matches_with_and_without_neighbor_list():
    def run(skin):
        s = ParticleSystem.chains(4, 8, 0.8, 1.0, k=60.0, r0=1.0, seed=5)
        pot = LennardJones(cutoff=1.9, neighbor_skin=skin) + HarmonicBond()
        SimulationEngine(s, pot, VelocityVerlet(), dt=0.002).run(400, sample_every=100)
        return s

    a, b = run(None), run(0.2)
    assert np.max(np.abs(a.minimum_image(a.positions - b.positions))) < 1e-7


def test_changing_the_topology_invalidates_caches():
    for skin in (None, 0.3):
        s = three_beads()
        s.topology = Topology()  # start without bonds
        lj = LennardJones(cutoff=2.5, shift=False, neighbor_skin=skin)
        before = lj.compute(s).energy
        s.topology.add_bond(0, 1, k=1.0, r0=1.0)
        after = lj.compute(s).energy
        assert after == pytest.approx(before - float(lj.pair_energy(0.9)))


# ---------------------------------------------------------------- engine metadata


def test_result_metadata_describes_bonded_potentials_and_is_json_safe(tmp_path):
    s = ParticleSystem.chains(4, 8, 0.8, 1.0, k=40.0, r0=1.0, seed=6)
    pot = LennardJones(cutoff=1.9, neighbor_skin=0.2) + HarmonicBond()
    res = SimulationEngine(s, pot, dt=0.002).run(20, sample_every=10)
    md = res.metadata
    assert md["n_bonds"] == 56 and md["cutoff"] == 1.9 and md["epsilon"] == 1.0
    comps = md["potential_parameters"]["components"]
    assert [c["name"] for c in comps] == ["LennardJones", "HarmonicBond"]
    assert comps[0]["exclude_bonded"] is True
    json.dumps(md)  # must be serialisable
    save_result(res, tmp_path / "bonded.npz")


def test_engine_still_accepts_duck_typed_potentials():
    class Spring:  # does not subclass Potential and has no extra hooks
        def compute(self, system):
            from mdkit.potentials.base import PotentialResult

            return PotentialResult(0.5 * float(np.sum(system.positions**2)), -system.positions, 0.0)

    s = ParticleSystem.lattice(3, 0.5, 1.0, seed=1)
    res = SimulationEngine(s, Spring(), dt=0.01).run(10, sample_every=5)
    assert res.metadata["potential_parameters"] == {} and res.metadata["n_bonds"] == 0


# ------------------------------------------------------------ LJ tail corrections


@pytest.mark.parametrize("dim", [2, 3])
def test_tail_corrections_match_numerical_integrals(dim):
    lj = LennardJones(cutoff=2.5)
    rho = 0.75
    r = np.linspace(2.5, 4000.0, 4_000_001)
    u = lj.pair_energy(r)
    f = lj.pair_force(r)  # -du/dr
    area = 4 * np.pi * r**2 if dim == 3 else 2 * np.pi * r
    integ = getattr(np, "trapezoid", None) or np.trapz
    u_tail = 0.5 * rho * integ(u * area, r)
    p_tail = (rho**2 / (2 * dim)) * integ(r * f * area, r)
    assert lj.tail_energy_per_particle(rho, dim) == pytest.approx(u_tail, rel=1e-4)
    assert lj.tail_pressure(rho, dim) == pytest.approx(p_tail, rel=1e-4)
    assert LennardJones(cutoff=None).tail_pressure(rho, dim) == 0.0
    with pytest.raises(ValueError):
        lj.tail_pressure(rho, 4)
