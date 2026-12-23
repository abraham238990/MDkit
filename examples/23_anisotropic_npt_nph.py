"""Examples of anisotropic NPT sampling and isotropic NPH dynamics."""

import numpy as np

from mdkit import (
    AnisotropicMonteCarloBarostat,
    IdealGas,
    Langevin,
    NPHIntegrator,
    ParticleSystem,
    SimulationEngine,
)

# Anisotropic NPT: three independent target pressures in an orthorhombic cell.
system = ParticleSystem.lattice(3, density=0.2, temperature=1.0, seed=7)
thermostat = Langevin(temperature=1.0, gamma=1.0, seed=11)
barostat = AnisotropicMonteCarloBarostat(
    target_stress=np.diag([0.8, 1.0, 1.2]),
    temperature=1.0,
    interval=5,
    max_strain=0.004,
    mode="diagonal",
    seed=13,
)
result = SimulationEngine(
    system,
    IdealGas(),
    thermostat,
    dt=0.001,
    barostat=barostat,
    sample_pressure_tensor=True,
).run(100, sample_every=5)
print("Anisotropic NPT acceptance:", result.metadata["barostat_acceptance_rate"])
print("Last pressure tensor:\n", result.pressure_tensor[-1])

# NPH: isotropic cell dynamics with the extended enthalpy tracked explicitly.
nph_system = ParticleSystem.lattice(3, density=0.2, temperature=0.5, seed=17)
nph = NPHIntegrator(pressure=0.1, piston_mass=1000.0)
nph_result = SimulationEngine(nph_system, IdealGas(), nph, dt=1e-4).run(
    100, sample_every=10,
)
print("NPH extended-enthalpy drift:", nph_result.energy_drift())
