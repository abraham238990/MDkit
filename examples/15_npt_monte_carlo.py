"""NPT sampling with Langevin NVT dynamics and an isotropic MC barostat."""

from mdkit import (
    Langevin,
    LennardJones,
    MonteCarloBarostat,
    ParticleSystem,
    SimulationEngine,
)


system = ParticleSystem.lattice(4, density=0.4, temperature=1.0, seed=21)
thermostat = Langevin(temperature=1.0, gamma=1.0, seed=22)
barostat = MonteCarloBarostat(
    pressure=1.0,
    temperature=1.0,
    interval=25,
    max_log_volume_change=0.015,
    seed=23,
)

result = SimulationEngine(
    system,
    LennardJones(cutoff=2.5, neighbor_skin=0.15, exclude_bonded=False),
    thermostat,
    dt=0.002,
    barostat=barostat,
).run(steps=5000, sample_every=25, save_trajectory_every=100)

print("Ensemble:", result.metadata["ensemble"])
print("Mean volume:", result.volumes.mean())
print("Barostat acceptance:", result.metadata["barostat_acceptance_rate"])
