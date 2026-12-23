"""Regression and convergence tests for the v1.3.0 electrostatics methods."""

from __future__ import annotations

import numpy as np
import pytest

from mdkit import Ewald, PME, PPPM, ParticleSystem


def charged_system(box_matrix, *, neutral=True):
    rng = np.random.default_rng(130)
    charges = np.array([1.0, -1.0, 1.0, -1.0, 0.5, -0.5, 0.7, -0.7])
    if not neutral:
        charges[-1] = -0.2
    fractional = rng.uniform(0.12, 0.88, size=(charges.size, 3))
    positions = fractional @ np.asarray(box_matrix, dtype=float).T
    return ParticleSystem(
        positions,
        np.zeros_like(positions),
        np.ones(charges.size),
        box_matrix=box_matrix,
        charges=charges,
    )


ORTHORHOMBIC = np.diag([12.0, 10.0, 11.0])
TRICLINIC = np.array(
    [
        [12.0, 0.0, 0.0],
        [1.7, 10.0, 0.0],
        [0.8, 1.1, 11.0],
    ]
)


@pytest.mark.parametrize("box", [ORTHORHOMBIC, TRICLINIC])
@pytest.mark.parametrize("method", [PME, PPPM])
def test_mesh_methods_match_direct_ewald_in_general_cells(box, method):
    system = charged_system(box)
    reference = Ewald(
        alpha=0.35,
        real_cutoff=4.2,
        kmax=9,
        exclude_bonded=False,
    ).compute(system)
    approximate = method(
        alpha=0.35,
        real_cutoff=4.2,
        mesh=(40, 40, 40),
        exclude_bonded=False,
    ).compute(system)

    assert approximate.energy == pytest.approx(reference.energy, abs=2e-6)
    force_rms = np.sqrt(np.mean((approximate.forces - reference.forces) ** 2))
    assert force_rms < 4e-6
    assert np.all(np.isfinite(approximate.forces))


def test_pme_energy_and_force_errors_decrease_with_mesh_refinement():
    system = charged_system(TRICLINIC)
    reference = Ewald(
        alpha=0.35,
        real_cutoff=4.2,
        kmax=9,
        exclude_bonded=False,
    ).compute(system)
    errors = []
    for mesh in (24, 48):
        result = PME(
            alpha=0.35,
            real_cutoff=4.2,
            mesh=mesh,
            exclude_bonded=False,
        ).compute(system)
        energy_error = abs(result.energy - reference.energy)
        force_error = np.sqrt(np.mean((result.forces - reference.forces) ** 2))
        errors.append((energy_error, force_error))
    assert errors[1][0] < errors[0][0]
    assert errors[1][1] < errors[0][1]


def test_pppm_force_error_decreases_with_mesh_refinement():
    system = charged_system(ORTHORHOMBIC)
    reference = Ewald(
        alpha=0.35,
        real_cutoff=4.2,
        kmax=9,
        exclude_bonded=False,
    ).compute(system)
    errors = []
    for mesh in (24, 48):
        result = PPPM(
            alpha=0.35,
            real_cutoff=4.2,
            mesh=mesh,
            exclude_bonded=False,
        ).compute(system)
        errors.append(np.sqrt(np.mean((result.forces - reference.forces) ** 2)))
    assert errors[1] < errors[0]


@pytest.mark.parametrize("method", [Ewald, PME, PPPM])
def test_non_neutral_cell_requires_explicit_background(method):
    system = charged_system(ORTHORHOMBIC, neutral=False)
    kwargs = {"alpha": 0.35, "real_cutoff": 4.2, "exclude_bonded": False}
    if method is Ewald:
        kwargs["kmax"] = 7
    else:
        kwargs["mesh"] = 32
    with pytest.raises(ValueError, match="neutralizing_background=True"):
        method(**kwargs).compute(system)

    result = method(**kwargs, neutralizing_background=True).compute(system)
    assert np.isfinite(result.energy)
    assert np.all(np.isfinite(result.forces))
    assert method(**kwargs, neutralizing_background=True).metadata()[
        "neutralizing_background"
    ] is True


@pytest.mark.parametrize("method", [Ewald, PME, PPPM])
def test_uniform_background_energy_and_virial_follow_volume_scaling(method):
    system = charged_system(ORTHORHOMBIC, neutral=False)
    kwargs = {
        "alpha": 0.35,
        "real_cutoff": 4.2,
        "neutralizing_background": True,
        "exclude_bonded": False,
    }
    if method is Ewald:
        kwargs["kmax"] = 8
    else:
        kwargs["mesh"] = 32
    potential = method(**kwargs)
    result = potential.compute(system)
    h = 2e-6
    energies = []
    for scale in (1.0 + h, 1.0 - h):
        scaled = ParticleSystem(
            system.positions * scale,
            system.velocities,
            system.masses,
            box_matrix=system.box_matrix * scale,
            charges=system.charges,
        )
        energies.append(potential.energy(scaled))
    numerical_virial = -(energies[0] - energies[1]) / (2.0 * h)
    assert result.virial == pytest.approx(numerical_virial, rel=2e-5, abs=2e-7)


def test_spherical_surface_correction_force_matches_energy_derivative():
    system = charged_system(TRICLINIC)
    potential = Ewald(
        alpha=0.35,
        real_cutoff=4.2,
        kmax=9,
        surface_dielectric="vacuum",
        exclude_bonded=False,
    )
    result = potential.compute(system)
    h = 1e-6
    plus, minus = system.copy(), system.copy()
    plus.positions[0, 0] += h
    minus.positions[0, 0] -= h
    numerical_force = -(potential.energy(plus) - potential.energy(minus)) / (2.0 * h)
    assert result.forces[0, 0] == pytest.approx(numerical_force, rel=2e-5, abs=2e-7)


def test_spherical_surface_correction_virial_matches_uniform_scaling():
    system = charged_system(ORTHORHOMBIC)
    potential = Ewald(
        alpha=0.35,
        real_cutoff=4.2,
        kmax=9,
        surface_dielectric=1.0,
        exclude_bonded=False,
    )
    result = potential.compute(system)
    h = 2e-6
    energies = []
    for scale in (1.0 + h, 1.0 - h):
        scaled = ParticleSystem(
            system.positions * scale,
            system.velocities,
            system.masses,
            box_matrix=system.box_matrix * scale,
            charges=system.charges,
        )
        energies.append(potential.energy(scaled))
    numerical_virial = -(energies[0] - energies[1]) / (2.0 * h)
    assert result.virial == pytest.approx(numerical_virial, rel=2e-5, abs=2e-7)


def test_finite_surface_dielectric_rejects_charged_cell():
    system = charged_system(ORTHORHOMBIC, neutral=False)
    potential = Ewald(
        alpha=0.35,
        real_cutoff=4.2,
        kmax=7,
        neutralizing_background=True,
        surface_dielectric="vacuum",
        exclude_bonded=False,
    )
    with pytest.raises(ValueError, match="finite surface_dielectric requires a neutral cell"):
        potential.compute(system)


def test_surface_dielectric_validation_and_metadata():
    with pytest.raises(ValueError, match="surface_dielectric"):
        Ewald(surface_dielectric=0.0)
    assert Ewald().metadata()["surface_dielectric"] == "tin-foil"
    assert Ewald(surface_dielectric="vacuum").metadata()["surface_dielectric"] == 1.0


def test_pppm_uses_spectral_force_interpolation_metadata():
    system = charged_system(ORTHORHOMBIC)
    potential = PPPM(alpha=0.35, real_cutoff=4.2, mesh=24, exclude_bonded=False)
    result = potential.compute(system)
    assert np.isfinite(result.energy)
    metadata = potential.metadata()
    assert "PPPM" in metadata["method"]
    assert "ik differentiation" in metadata["force_interpolation"]



def test_direct_ewald_converges_with_reciprocal_kmax():
    system = charged_system(ORTHORHOMBIC)
    reference = Ewald(
        alpha=0.45,
        real_cutoff=4.2,
        kmax=10,
        exclude_bonded=False,
    ).compute(system)
    errors = []
    for kmax in (2, 3, 5):
        result = Ewald(
            alpha=0.45,
            real_cutoff=4.2,
            kmax=kmax,
            exclude_bonded=False,
        ).compute(system)
        errors.append(abs(result.energy - reference.energy))
    assert errors[2] < errors[1] < errors[0]


def test_pppm_force_is_close_to_finite_difference_of_mesh_energy():
    system = charged_system(TRICLINIC)
    potential = PPPM(
        alpha=0.35,
        real_cutoff=4.2,
        mesh=56,
        exclude_bonded=False,
    )
    result = potential.compute(system)
    h = 1e-6
    plus, minus = system.copy(), system.copy()
    plus.positions[0, 0] += h
    minus.positions[0, 0] -= h
    numerical = -(potential.energy(plus) - potential.energy(minus)) / (2.0 * h)
    assert result.forces[0, 0] == pytest.approx(numerical, abs=1e-7)


@pytest.mark.parametrize("method", [Ewald, PME, PPPM])
def test_surface_correction_is_applied_consistently_by_all_methods(method):
    system = charged_system(TRICLINIC)
    kwargs = {"alpha": 0.35, "real_cutoff": 4.2, "exclude_bonded": False}
    if method is Ewald:
        kwargs["kmax"] = 9
    else:
        kwargs["mesh"] = 32

    conducting = method(**kwargs, surface_dielectric="tin-foil").compute(system)
    vacuum = method(**kwargs, surface_dielectric="vacuum").compute(system)

    dipole = np.sum(system.charges[:, None] * system.positions, axis=0)
    expected_energy = 2.0 * np.pi * np.dot(dipole, dipole) / (3.0 * system.volume)
    coefficient = 2.0 * np.pi / (3.0 * system.volume)
    expected_force = -2.0 * coefficient * system.charges[0] * dipole

    assert vacuum.energy - conducting.energy == pytest.approx(expected_energy, abs=2e-10)
    assert np.allclose(vacuum.forces[0] - conducting.forces[0], expected_force, atol=2e-10)


def test_ewald_alpha_and_kmax_are_converged_together():
    charges = np.array([1.0, -1.0, 1.0, -1.0, 0.5, -0.5, 0.7, -0.7])
    fractional = np.array(
        [
            [0.13, 0.16, 0.18], [0.31, 0.24, 0.37],
            [0.53, 0.67, 0.28], [0.76, 0.82, 0.71],
            [0.24, 0.78, 0.53], [0.84, 0.31, 0.43],
            [0.41, 0.43, 0.81], [0.65, 0.22, 0.57],
        ]
    )
    box = np.diag([24.0, 22.0, 26.0])
    positions = fractional @ box.T
    system = ParticleSystem(
        positions, np.zeros_like(positions), np.ones(charges.size),
        box_matrix=box, charges=charges,
    )
    reference = Ewald(
        alpha=0.45, real_cutoff=10.5, kmax=24, exclude_bonded=False
    ).compute(system)
    coarse = Ewald(
        alpha=0.5, real_cutoff=10.5, kmax=10, exclude_bonded=False
    ).compute(system)
    refined = Ewald(
        alpha=0.5, real_cutoff=10.5, kmax=16, exclude_bonded=False
    ).compute(system)
    alternate_split = Ewald(
        alpha=0.35, real_cutoff=10.5, kmax=16, exclude_bonded=False
    ).compute(system)

    assert abs(refined.energy - reference.energy) < abs(coarse.energy - reference.energy)
    assert abs(alternate_split.energy - reference.energy) < 1e-7
    assert np.sqrt(np.mean((alternate_split.forces - reference.forces) ** 2)) < 1e-7
