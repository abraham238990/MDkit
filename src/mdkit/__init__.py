"""MDkit: a modular Python toolkit for classical molecular dynamics."""

from mdkit.analysis.comparison import IntegratorComparison, compare_integrators
from mdkit.analysis.maxwell_boltzmann import (
    maxwell_boltzmann_speed_pdf,
    maxwell_boltzmann_velocity_pdf,
)
from mdkit.analysis.rdf import radial_distribution
from mdkit.integrators.base import Integrator
from mdkit.integrators.euler_cromer import EulerCromer
from mdkit.integrators.langevin import Langevin, LangevinBAOAB
from mdkit.integrators.leapfrog import Leapfrog
from mdkit.integrators.verlet import Verlet
from mdkit.integrators.velocity_verlet import VelocityVerlet
from mdkit.potentials.lennard_jones import LennardJones
from mdkit.simulation.engine import SimulationEngine, SimulationResult
from mdkit.system.particle_system import ParticleSystem

PositionVerlet = Verlet
__version__ = "0.3.0"

__all__ = [
    "EulerCromer",
    "Integrator",
    "IntegratorComparison",
    "Leapfrog",
    "Langevin",
    "LangevinBAOAB",
    "LennardJones",
    "maxwell_boltzmann_speed_pdf",
    "maxwell_boltzmann_velocity_pdf",
    "ParticleSystem",
    "PositionVerlet",
    "SimulationEngine",
    "SimulationResult",
    "VelocityVerlet",
    "Verlet",
    "__version__",
    "compare_integrators",
    "radial_distribution",
]
