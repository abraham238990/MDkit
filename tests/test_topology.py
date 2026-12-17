import numpy as np
import pytest

from mdkit import ParticleSystem, Topology


def test_bond_is_normalised_and_validated():
    t = Topology()
    assert t.add_bond(3, 1, k=2.0, r0=1.5) == 0
    assert t.has_bond(1, 3) and t.has_bond(3, 1)
    assert np.array_equal(t.pairs, [[1, 3]])
    with pytest.raises(ValueError, match="itself"):
        t.add_bond(2, 2)
    with pytest.raises(ValueError, match="already exists"):
        t.add_bond(1, 3)
    with pytest.raises(ValueError, match="non-negative"):
        t.add_bond(0, 1, k=-1.0)
    with pytest.raises(ValueError, match="finite"):
        t.add_bond(0, 1, r0=float("inf"))
    with pytest.raises(ValueError, match="indices"):
        t.add_bond(-1, 2)
    with pytest.raises(ValueError, match="indices"):
        t.add_bond(0.5, 2)


def test_unspecified_parameters_are_nan_and_arrays_refresh():
    t = Topology()
    t.add_bond(0, 1)
    assert np.isnan(t.k[0]) and np.isnan(t.r0[0])
    v = t.version
    t.add_bond(1, 2, k=5.0, r0=1.0)
    assert t.version > v and t.n_bonds == len(t) == 2
    assert np.array_equal(t.k[1:], [5.0])
    with pytest.raises(ValueError):
        t.pairs[0, 0] = 9  # read-only view


def test_chain_and_ring_builders():
    t = Topology.chain(4, n_chains=3, k=1.0, r0=1.0)
    assert t.n_bonds == 9
    assert t.has_bond(0, 1) and t.has_bond(4, 5) and not t.has_bond(3, 4)
    ring = Topology.ring(5)
    assert ring.n_bonds == 5 and ring.has_bond(0, 4)
    with pytest.raises(ValueError):
        Topology.chain(1)
    with pytest.raises(ValueError):
        Topology.ring(2)


def test_excluded_pairs_by_depth():
    chain = Topology.chain(5)  # 0-1-2-3-4
    assert {tuple(p) for p in chain.excluded_pairs(1)} == {(0, 1), (1, 2), (2, 3), (3, 4)}
    d2 = {tuple(p) for p in chain.excluded_pairs(2)}
    assert (0, 2) in d2 and (1, 3) in d2 and (0, 3) not in d2
    assert (0, 3) in {tuple(p) for p in chain.excluded_pairs(3)}
    ring = Topology.ring(6)
    assert (0, 3) in {tuple(p) for p in ring.excluded_pairs(3)}  # shortest path 3 either way
    with pytest.raises(ValueError):
        chain.excluded_pairs(0)


def test_molecules_and_degree():
    t = Topology()
    t.add_bonds([(0, 1), (1, 2), (4, 5)])  # particle 3 is free
    labels = t.molecule_labels(7)
    assert labels[0] == labels[1] == labels[2]
    assert labels[4] == labels[5] != labels[0]
    assert len({labels[3], labels[6], labels[0], labels[4]}) == 4
    mols = t.molecules(7)
    assert sorted(len(m) for m in mols) == [2, 3]
    assert np.array_equal(t.degree(7), [1, 2, 1, 0, 1, 1, 0])
    with pytest.raises(ValueError, match="beyond"):
        t.degree(3)


def test_copy_is_independent_and_roundtrips_through_dict():
    t = Topology()
    t.add_bond(0, 1, k=3.0, r0=1.0)
    t.add_bond(1, 2)  # defaults left open
    c = t.copy()
    c.add_bond(2, 3)
    assert t.n_bonds == 2 and c.n_bonds == 3
    back = Topology.from_dict(t.to_dict())
    assert np.array_equal(back.pairs, t.pairs)
    assert np.allclose(back.k, t.k, equal_nan=True)
    assert np.allclose(back.r0, t.r0, equal_nan=True)


def test_system_validates_and_copies_topology():
    s = ParticleSystem.lattice(3, 0.5, 1.0, seed=1)  # 27 particles
    bad = Topology()
    bad.add_bond(0, 40)
    with pytest.raises(ValueError, match="particle 40"):
        s.topology = bad
    with pytest.raises(ValueError, match="particle 40"):
        ParticleSystem(s.positions, s.velocities, s.masses, s.box_size, topology=bad)

    s.topology = Topology.chain(3, n_chains=2, k=1.0, r0=1.0)
    c = s.copy()
    c.topology.add_bond(10, 11)
    assert s.topology.n_bonds == 4 and c.topology.n_bonds == 5
    assert ParticleSystem.lattice(3, 0.5, 1.0, seed=1).topology is None


@pytest.mark.parametrize("dim,n_side", [(3, 4), (2, 6)])
def test_chain_lattice_builder(dim, n_side):
    length = n_side ** (dim - 1)
    s = ParticleSystem.chains(n_side, length, 0.8, 1.0, k=50.0, r0=1.0, dim=dim, seed=2)
    n = n_side**dim
    assert s.n_particles == n and s.topology.n_bonds == n - n // length
    i, j = s.topology.pairs.T
    r = np.linalg.norm(s.minimum_image(s.positions[i] - s.positions[j]), axis=1)
    assert np.allclose(r, (1 / 0.8) ** (1 / dim))  # serpentine path: nearest neighbours
    assert len({tuple(np.round(p, 8)) for p in s.positions}) == n  # no overlaps
    assert np.allclose((s.masses[:, None] * s.velocities).sum(axis=0), 0, atol=1e-12)
    with pytest.raises(ValueError, match="divide"):
        ParticleSystem.chains(4, 5, 0.8, 1.0)


def test_topology_stores_and_roundtrips_all_bonded_terms():
    topology = Topology()
    topology.add_bond(0, 1, k=100.0, r0=1.0, morse_depth=2.0, morse_alpha=1.5)
    topology.add_angle(0, 1, 2, force_constant=20.0, theta0=1.8)
    topology.add_dihedral(0, 1, 2, 3, force_constant=3.0, multiplicity=2, phase=0.4)
    topology.add_improper(0, 1, 2, 3, force_constant=8.0, phi0=0.2)

    restored = Topology.from_dict(topology.to_dict())
    assert restored.max_index == 3
    assert np.array_equal(restored.pairs, topology.pairs)
    assert np.array_equal(restored.angles, topology.angles)
    assert np.array_equal(restored.dihedrals, topology.dihedrals)
    assert np.array_equal(restored.impropers, topology.impropers)
    assert np.allclose(restored.morse_depth, topology.morse_depth)
    assert np.allclose(restored.morse_alpha, topology.morse_alpha)
    assert np.allclose(restored.dihedral_phase, topology.dihedral_phase)
    assert restored.copy().n_impropers == 1


def test_topology_rejects_duplicate_or_invalid_angular_terms():
    topology = Topology()
    topology.add_angle(0, 1, 2, force_constant=2.0, theta0=np.pi / 2)
    with pytest.raises(ValueError):
        topology.add_angle(2, 1, 0, force_constant=2.0, theta0=np.pi / 2)
    with pytest.raises(ValueError):
        topology.add_dihedral(0, 1, 2, 3, multiplicity=0)
    with pytest.raises(ValueError):
        topology.add_improper(0, 1, 1, 3)
