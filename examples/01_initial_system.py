"""Build a Lennard-Jones starting configuration and inspect it."""

from mdkit import ParticleSystem
from mdkit.properties.energy import temperature, total_momentum

system = ParticleSystem.lattice(n_per_side=6, density=0.8, temperature=1.0, dim=3, seed=42)

print(f"N = {system.n_particles}, L = {system.box_size:.3f}, rho* = {system.density:.3f}")
print(f"T* = {temperature(system):.4f}")
print(f"P_total = {total_momentum(system)}")
