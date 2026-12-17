import numpy as np
import pytest

from mdkit import (
    ParticleSystem,
    Topology,
    bond_lengths,
    end_to_end_distance,
    molecule_centers_of_mass,
    radius_of_gyration,
    unwrap_molecules,
)
from mdkit.io.system import load_system, save_system


def straight_chain_across_boundary(n=6, a=0.9, box=10.0):
    """A straight chain whose middle crosses the periodic boundary along x."""
    x = (9.0 + a * np.arange(n)) % box
    pos = np.column_stack([x, np.full(n, 3.0), np.full(n, 4.0)])
    return pos, Topology.chain(n), box


def test_bond_lengths_across_the_boundary_and_over_frames():
    pos, topo, box = straight_chain_across_boundary()
    assert np.allclose(bond_lengths(pos, topo, box), 0.9)
    traj = np.stack([pos, pos])
    assert bond_lengths(traj, topo, box).shape == (2, 5)
    assert bond_lengths(pos, Topology(), box).shape == (0,)
    with pytest.raises(ValueError, match="beyond"):
        bond_lengths(pos[:3], topo, box)


def test_unwrap_molecules_makes_the_chain_whole():
    pos, topo, box = straight_chain_across_boundary()
    whole = unwrap_molecules(pos, topo, box)
    assert np.allclose(np.diff(whole[:, 0]), 0.9)
    assert np.allclose(whole[:, 1:], pos[:, 1:])


def test_radius_of_gyration_and_end_to_end_of_a_straight_chain():
    n, a = 6, 0.9
    pos, topo, box = straight_chain_across_boundary(n, a)
    rg = radius_of_gyration(pos, topo, box)
    assert rg.shape == (1,)
    assert rg[0] == pytest.approx(a * np.sqrt((n**2 - 1) / 12))  # rigid rod of n beads
    assert end_to_end_distance(pos, topo, box)[0] == pytest.approx((n - 1) * a)
    com = molecule_centers_of_mass(pos, topo, box)[0]
    assert com[0] == pytest.approx(9.0 + a * (n - 1) / 2)  # not folded back into the cell


def test_trajectory_shapes_and_unbonded_particles_are_ignored():
    pos, topo, box = straight_chain_across_boundary()
    pos = np.vstack([pos, [[1.0, 1.0, 1.0], [2.0, 8.0, 8.0]]])  # two free particles
    traj = np.stack([pos, pos, pos])
    assert radius_of_gyration(traj, topo, box).shape == (3, 1)
    assert end_to_end_distance(traj, topo, box).shape == (3, 1)
    assert molecule_centers_of_mass(traj, topo, box).shape == (3, 1, 3)
    assert np.array_equal(unwrap_molecules(traj, topo, box)[:, 6:], traj[:, 6:])


def test_end_to_end_distance_is_nan_for_rings_and_branches():
    ring = Topology.ring(5)
    ang = 2 * np.pi * np.arange(5) / 5
    pos = np.column_stack([5 + np.cos(ang), 5 + np.sin(ang), np.full(5, 5.0)])
    assert np.isnan(end_to_end_distance(pos, ring, 12.0)[0])
    assert radius_of_gyration(pos, ring, 12.0)[0] == pytest.approx(1.0)

    star = Topology()
    star.add_bonds([(0, 1), (0, 2), (0, 3)])
    pos = np.array([[5, 5, 5], [6, 5, 5], [4, 5, 5], [5, 6, 5]], dtype=float)
    assert np.isnan(end_to_end_distance(pos, star, 12.0)[0])


def test_molecule_properties_use_masses():
    topo = Topology.chain(2)
    pos = np.array([[2.0, 5.0, 5.0], [3.0, 5.0, 5.0]])
    com = molecule_centers_of_mass(pos, topo, 10.0, masses=[1.0, 3.0])[0]
    assert com[0] == pytest.approx(2.75)
    assert radius_of_gyration(pos, topo, 10.0, masses=[1.0, 3.0])[0] == pytest.approx(
        np.sqrt((1 * 0.75**2 + 3 * 0.25**2) / 4)
    )


def test_system_roundtrip_keeps_topology(tmp_path):
    s = ParticleSystem.chains(4, 8, 0.8, 1.0, k=40.0, r0=1.0, seed=2)
    save_system(s, tmp_path / "chains.npz")
    back = load_system(tmp_path / "chains.npz")
    assert np.array_equal(back.positions, s.positions)
    assert np.array_equal(back.velocities, s.velocities)
    assert back.box_size == s.box_size
    assert np.array_equal(back.topology.pairs, s.topology.pairs)
    assert np.allclose(back.topology.k, s.topology.k)


def test_system_roundtrip_without_topology(tmp_path):
    s = ParticleSystem.lattice(3, 0.5, 1.0, seed=1)
    save_system(s, tmp_path / "free.npz")
    assert load_system(tmp_path / "free.npz").topology is None
