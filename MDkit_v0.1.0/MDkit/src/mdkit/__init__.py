"""MDkit: a modular Python toolkit for classical molecular dynamics."""

from mdkit.analysis.rdf import radial_distribution
from mdkit.integrators.velocity_verlet import VelocityVerlet
from mdkit.potentials.lennard_jones import LennardJones
from mdkit.simulation.engine import SimulationEngine, SimulationResult
from mdkit.system.particle_system import ParticleSystem

__version__ = "0.1.0"

__all__ = [
    "LennardJones",
    "ParticleSystem",
    "SimulationEngine",
    "SimulationResult",
    "VelocityVerlet",
    "__version__",
    "radial_distribution",
]
