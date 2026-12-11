"""Plot the Lennard-Jones pair energy and force."""

import matplotlib.pyplot as plt
import numpy as np

from mdkit import LennardJones

lj = LennardJones(cutoff=None)
r = np.linspace(0.9, 3.0, 400)

fig, ax = plt.subplots()
ax.plot(r, lj.pair_energy(r), label="U(r)")
ax.plot(r, lj.pair_force(r), label="F(r)")
ax.axhline(0, color="gray", lw=0.8)
ax.set_ylim(-3, 5)
ax.set_xlabel("r*")
ax.legend()
fig.savefig("lj_potential.png", dpi=150)
print("saved lj_potential.png")
