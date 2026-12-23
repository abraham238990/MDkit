# MDkit 1.5.0 — API reference

This document describes the supported public interface for the 1.x series. The
same interface is available from the `mdkit` namespace and, where useful, from
its corresponding subpackages (`mdkit.system`, `mdkit.potentials`,
`mdkit.integrators`, `mdkit.simulation`, `mdkit.analysis`, `mdkit.io`,
`mdkit.properties` and `mdkit.visualization`).

## 1. Units and conventions

Unless a different convention is explicitly supplied by the user, simulation
quantities use reduced Lennard-Jones units:

$$
\varepsilon = \sigma = m = k_B = 1.
$$

The code does not attach dimensional units to individual parameters. All
masses, lengths, energies, charges, temperatures, times and electrostatic
constants in a calculation must therefore use one internally consistent unit
system. `UnitSystem` converts numerical values between a chosen simulation
scale and SI; it does not modify a running simulation automatically.

Particle systems accept a scalar `box_size` (the original square/cubic API), a
vector of orthorhombic edge lengths, or a square lattice matrix. The columns
of the matrix are the periodic lattice vectors. `box=` and `box_matrix=` are
also accepted as constructor keywords. Positions are wrapped in fractional
coordinates, and pair separations use the nearest periodic image in Cartesian
space. The same support is available in 2D and 3D.

## 2. Stable root-level imports

The following names are exported by `mdkit` and listed in `mdkit.__all__`:

| Group | Public names |
| --- | --- |
| System and topology | `ParticleSystem`, `Topology`, `VerletNeighborList`, `NeighborListManager` |
| Potentials | `Potential`, `PotentialResult`, `CompositePotential`, `IdealGas`, `LennardJones`, `Coulomb`, `Morse`, `HarmonicBond`, `MorseBond`, `HarmonicAngle`, `PeriodicTorsion`, `HarmonicImproper`, `UreyBradley`, `RyckaertBellemans`, `Ewald`, `ParticleMeshEwald`, `ParticleParticleParticleMesh` |
| Potential aliases | `CoulombPotential`, `EwaldSummation`, `PME`, `PPPM` |
| Atom types | `AtomType`, `ForceField` |
| Integrators | `Integrator`, `EulerCromer`, `PositionVerlet`, `Verlet`, `Leapfrog`, `VelocityVerlet`, `ConstrainedVelocityVerlet`, `SHAKE`, `RATTLE`, `ConstraintConvergenceError`, `Langevin`, `LangevinBAOAB`, `NoseHoover`, `NPHIntegrator` |
| Simulation | `SimulationEngine`, `SimulationResult`, `MonteCarloBarostat`, `AnisotropicMonteCarloBarostat` |
| Analysis | `radial_distribution`, `mean_squared_displacement`, `unwrap_trajectory`, `velocity_autocorrelation`, `diffusion_coefficient`, `diffusion_from_msd`, `diffusion_from_vacf`, `DiffusionEstimate`, `green_kubo_autocorrelation`, `green_kubo_running_integral`, `viscosity_from_stress`, `thermal_conductivity_from_heat_flux`, `compare_integrators`, `IntegratorComparison`, molecular-geometry and Maxwell-Boltzmann helpers |
| Properties | `kinetic_energy`, `temperature`, `pressure`, `pressure_tensor`, `total_momentum`, `center_of_mass` |
| I/O | `save_system`, `load_system`, `save_result`, `load_result`, `StreamingTrajectoryWriter`, `open_streaming_trajectory` |
| Plotting | `plot_energy`, `plot_temperature`, `plot_rdf`, `plot_msd`, `plot_vacf`, `plot_green_kubo_integral`, and integrator/velocity plotting helpers |
| Units | `UnitSystem` |

`__version__` returns the installed package version. Plotting functions are
importable without Matplotlib installed; Matplotlib is needed only when a plot
is actually created. Install it with `pip install "mdkit[plot]"`.

## 3. Particle systems and topology

### `ParticleSystem`

```python
ParticleSystem(positions, velocities, masses, box_size=None, topology=None, charges=None, *, box=None, box_matrix=None)
```

`positions` and `velocities` must be finite arrays of shape `(N, 2)` or
`(N, 3)`. `masses` must contain `N` finite positive values. `charges` is
optional and defaults to zero. The topology, when supplied, must be a
`Topology` and may not refer to particle indices outside the system.

Useful properties are `n_particles`, `dim`, `volume`, `density`,
`degrees_of_freedom`, `box_matrix`, `box_lengths`, `cell_heights`,
`minimum_image_radius` and `is_orthorhombic`. `box_matrix` returns a copy;
its columns are the lattice vectors. `box_lengths` contains their lengths,
while `cell_heights` contains the perpendicular distances between opposite
faces. `box_size` remains a scalar for the original cubic/square case and
returns the matrix for other geometries. Methods include `copy()`, `wrap()`,
`set_box(value)`, `fractional_positions()`, `minimum_image(dr)` and
`remove_com_velocity()`. The `volume` is `abs(det(box_matrix))`.

Factories:

```python
ParticleSystem.lattice(n_per_side, density, temperature, dim=3, seed=None, charges=None)
ParticleSystem.chains(n_per_side, chain_length, density, temperature,
                      k=None, r0=None, dim=3, seed=None, charges=None)
```

Both factories create periodic systems with reproducible initial velocities
when a seed is supplied. They remove center-of-mass velocity and rescale the
initial kinetic energy to the requested temperature. The lattice factory
places particles on a square/cubic grid; the chains factory constructs
non-overlapping chain configurations and a matching bond topology.

### `Topology`

A topology stores fixed connectivity and per-term bonded parameters. Indices
are zero-based. The main editing methods are:

```python
topology = Topology()
topology.add_bond(i, j, k=None, r0=None, morse_depth=None, morse_alpha=None)
topology.add_angle(i, j, k, force_constant=None, theta0=None,
                   ub_force_constant=None, ub_distance=None)
topology.add_dihedral(i, j, k, l, force_constant=None,
                      multiplicity=1, phase=0.0)
topology.add_improper(i, j, k, l, force_constant=None, phi0=0.0)
topology.add_rb_dihedral(i, j, k, l, coefficients=[C0, C1, C2, C3, C4, C5])
topology.add_constraint(i, j, length)
topology.add_rigid_molecule(indices, system)
```

Angular quantities are in radians. A `None` bonded parameter means that the
corresponding potential-level default is used. The topology also stores Urey--Bradley 1--3 parameters, six-coefficient
Ryckaert--Bellemans torsions and fixed pair-distance constraints. It offers
`add_rigid_molecule(indices, system)` to add an independent constraint set
for a non-collinear rigid group (3N-6 distances in 3D, 2N-3 in 2D). It also
provides chain/ring constructors, graph-distance exclusions, molecular
connected components, copying and dictionary serialization. Connectivity is static:
`MorseBond` changes the energy associated with an existing bond but does not
create or remove bonds.

## 4. Potentials and force fields

All potentials implement `compute(system)` and return a `PotentialResult`
containing total energy, an `(N, dim)` force array and the virial. Potentials
can be combined with `+`, for example:

```python
potential = LennardJones(cutoff=2.5) + HarmonicBond(k=100.0, r0=1.0)
```

A custom potential can subclass `Potential` and implement `compute(system)`.
Its returned energy, forces and virial must be finite and use the same unit
convention as the system.

### Main non-bonded potentials

- `LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.5, shift=True,
  neighbor_skin=None, exclude_bonded=True, exclusion_depth=1,
  neighbor_list=None, force_shift=False, particle_epsilon=None,
  particle_sigma=None, mixing_rule="lorentz-berthelot", one_four_scale=None,
  block_size=256)`. Supports scalar or per-particle LJ parameters, Lorentz–
  Berthelot or geometric mixing, blocked direct evaluation, optional shared
  Verlet lists, topological exclusions and optional 1–4 scaling. `shift=True`
  shifts the energy at the cutoff; `force_shift=True` additionally makes both
  energy and force continuous at the cutoff. The cutoff must be compatible
  with the minimum-image restriction.
- `Coulomb(coulomb_constant=1.0, cutoff=None, shift="force",
  neighbor_skin=None, neighbor_list=None, exclude_bonded=True,
  exclusion_depth=1, one_four_scale=None, block_size=256)`. Evaluates the
  direct pair interaction with an optional finite cutoff and energy/force
  shift. This is not an Ewald-type long-range solver.
- `Morse(depth=1.0, alpha=2.0, r_e=1.0, cutoff=None, shift=False, ...)`
  evaluates a pairwise Morse interaction.
- `IdealGas()` is a zero-interaction potential useful for free-particle tests
  and algorithm validation.

`VerletNeighborList(cutoff, skin, adaptive=True, max_pairs_per_chunk=65536)`
stores candidates out to `cutoff + skin`. Its cell traversal visits each
unordered cell pair once and evaluates candidate distances in bounded blocks.
The default rebuild test uses the sum of the two largest displacements since
the previous build; set `adaptive=False` to use the conservative historical
condition based on twice the maximum displacement. The cutoff plus skin must
not exceed the unique-image radius. `statistics()` returns build and occupancy
counters.

`NeighborListManager(skin=0.3, adaptive=True, max_pairs_per_chunk=65536)`
keeps independent lists for interaction classes and cutoffs:

```python
manager = NeighborListManager(skin=0.3)
lj_list = manager.for_interaction("lennard-jones", cutoff=2.5)
coulomb_list = manager.for_interaction("coulomb", cutoff=3.0)
lj = LennardJones(cutoff=2.5, neighbor_list=lj_list)
```

Repeated requests with the same interaction name, cutoff and skin return the
same object. Different names or cutoffs create separate lists. A single
`VerletNeighborList` can still be shared manually when that is preferable.
For homogeneous distributions, construction is approximately O(N + K), with
K the number of candidate pairs. Dense clusters can make K quadratic in N.

### Bonded potentials

`HarmonicBond`, `MorseBond`, `HarmonicAngle`, `PeriodicTorsion`,
`HarmonicImproper`, `UreyBradley` and `RyckaertBellemans` read connectivity
and optional per-term parameters from the system topology. For Urey--Bradley,
`U = 0.5*k_UB*(r_13-r_UB)^2` acts on the terminal atoms of each angle and is
combined separately from the harmonic angle term. The six Ryckaert--Bellemans
coefficients use `U(phi) = sum(C_n*cos(phi-pi)**n, n=0..5)`. Torsions require
3D coordinates. The force field does not infer these bonded terms automatically.

### Ewald, PME and PPPM

`Ewald(alpha=0.3, real_cutoff=4.5, kmax=5, ...)` evaluates explicit real- and
reciprocal-space sums and is the reference method for the mesh solvers.
`ParticleMeshEwald(alpha=0.3, real_cutoff=4.5, mesh=32, order=4, ...)` uses
B-spline charge assignment and 3D FFTs. `PME` is its short alias.
`ParticleParticleParticleMesh(...)` uses the same mesh energy and real-space
term, but obtains forces with spectral `ik` differentiation and B-spline
interpolation. `PPPM` is its short alias.

All three methods support 3D orthorhombic and triclinic cells through the full
box matrix. The mesh is defined in fractional coordinates; pass an integer for
equal mesh dimensions or a three-item tuple for a non-cubic mesh. Converge
`alpha`, `real_cutoff`, `kmax` (Ewald) and mesh resolution (PME/PPPM) together.
Compare energy, forces and virial against direct Ewald.

Both mesh solvers and direct Ewald accept two optional electrostatic
corrections:

- `neutralizing_background=False`: by default, a non-neutral cell raises an
  error. Set it to `True` to add the uniform jellium energy
  `-pi * coulomb_constant * Q**2 / (2 * alpha**2 * volume)`. This correction
  adds no particle forces. It models a uniform compensating background; it is
  not a substitute for explicit counterions.
- `surface_dielectric="tin-foil"`: the default conducting boundary has no
  surface term. Set it to `"vacuum"` or a positive external dielectric constant
  to add the spherical dipole correction
  `2*pi*k_e*|M|**2 / ((2*epsilon_out + 1)*V)`. A finite dielectric requires a
  neutral cell because the dipole of a charged cell depends on the origin.
  This expression assumes a spherical macroscopic boundary.

Topological 1–2/1–3 exclusions and optional 1–4 scaling are applied through
analytic pair corrections.

### `AtomType` and `ForceField`

`AtomType(name, mass, charge, sigma, epsilon)` defines non-bonded atom data.
Mass and `sigma` must be finite and positive; charge must be finite; `epsilon`
may be zero (for a site without an LJ well), but not negative.
`ForceField(atom_types)` stores a registry. `assign(system, particle_types, ...)`
assigns particle masses and charges and returns a heterogeneous LJ potential.
`assign_nonbonded(...)` returns separate LJ and direct-Coulomb potentials.
This is a non-bonded atom-type layer, not an automatic AMBER, CHARMM or OPLS
parameterization or topology-file parser.

## 5. Integrators and simulation

`SimulationEngine(system, potential, integrator=None, dt=0.005, barostat=None, sample_pressure_tensor=False)`
coordinates the dynamics. If no integrator is supplied, `VelocityVerlet` is
used. `run()` returns a `SimulationResult`:

```python
result = engine.run(
    steps=10000,
    sample_every=20,
    save_trajectory_every=100,
    save_velocities=True,
    save_unwrapped_trajectory=True,
)
```

`sample_every` controls thermodynamic samples. The initial state is sampled
at time zero. When trajectory saving is enabled, the initial frame is stored
and additional frames are stored at exact multiples of
`save_trajectory_every`. A final partial interval is not added automatically.
`save_velocities` and `save_unwrapped_trajectory` require trajectory saving.
The unwrapped-coordinate reconstruction assumes that each physical
integration-step displacement is smaller than the unique-image radius of the
cell; reduce the time step when that condition is not satisfied.

`SimulationResult` contains `time`, `kinetic`, `potential`, `temperature`,
`pressure`, `momentum`, `metadata`, and optional `trajectory`, `velocities`,
`frame_times`, `unwrapped_trajectory`, `volumes`, and `box_matrices`. The latter
contains the cell matrix at every thermodynamic sample. `total` returns kinetic
plus potential energy; `energy_drift()` reports the maximum relative energy
deviation using a safe initial-energy scale. For NPH results, it uses
`extended_energy` when available. `pressure_tensor` and `extended_energy` are
optional arrays and are included in `.npz` result files when present. `box_matrices`
is also saved and loaded; older result files without it remain supported.

Integrators declare the ensemble convention used by the engine:

- `EulerCromer`, `PositionVerlet`/`Verlet`, `Leapfrog` and `VelocityVerlet`
  are deterministic NVE integrators.
- `LangevinBAOAB` (alias `Langevin`) uses stochastic BAOAB dynamics and reports
  NVT. Set a seed for reproducible random numbers.
- `NoseHoover` implements a single-thermostat-degree-of-freedom Nosé–Hoover
  method and reports NVT. It may be non-ergodic for small or nearly harmonic
  systems; it is not a Nosé–Hoover chain implementation.
- `ConstrainedVelocityVerlet(tolerance=1e-10, max_iterations=100)` is an NVE
  integrator for fixed pair distances. It applies SHAKE to positions after the
  drift and RATTLE to velocities after each half-kick. The engine also projects
  the initial positions and velocities before the first force evaluation.
  Temperature degrees of freedom are reduced by the number of constraints.
- `SHAKE(tolerance=1e-10, max_iterations=100)` and
  `RATTLE(tolerance=1e-10, max_iterations=100)` expose the position and
  velocity projections independently. They require `Topology` distance
  constraints and raise `ConstraintConvergenceError` when the iterative
  projection does not converge.

The constrained integrator is currently intended for NVE. Do not combine it
with Langevin, Nosé--Hoover, Monte Carlo barostats or `NPHIntegrator`; those
methods need constraint projections derived for their own extended or
stochastic equations. User-defined constraint sets should be independent and
geometrically consistent. Distances must fit within the unique-image radius.

`MonteCarloBarostat(pressure, temperature, interval=25,
max_log_volume_change=0.02, seed=None)` can be attached to an NVT integrator
to obtain isotropic NPT sampling. It proposes volume moves symmetrically in
`ln(V)` and uses a Metropolis criterion. Orthorhombic and triclinic cells
are accepted, but all lattice vectors are scaled by the same factor, so the
cell shape is preserved. The barostat does not control directional stresses.
Instantaneous pressure and volume fluctuate; the target pressure is an
ensemble parameter, not a fixed instantaneous value.

## 6. Analysis and physical properties

Analysis functions accept NumPy arrays or the result/mapping objects described
by their docstrings. The most-used functions are:

- `radial_distribution(trajectory, box_size, n_bins=100, r_max=None)` returns
  the radial-bin centers and `g(r)` for 2D or 3D trajectories. `box_size` may
  be a scalar, a vector of edge lengths or a lattice matrix; the default
  `r_max` is the unique-image radius.
- `mean_squared_displacement(source, ...)` returns lag times and MSD. It can
  use stored unwrapped coordinates, explicit unwrapping or FFT/direct methods;
  trajectories must have uniformly spaced frames.
- `velocity_autocorrelation(source, ...)` returns lag times and VACF. Velocity
  frames must be saved during the simulation; they cannot be recovered from
  positions alone.
- `diffusion_coefficient(source, method="msd"|"vacf", ...)` returns a
  `DiffusionEstimate` with a selected fit/integration window and diagnostics.
  Inspect the fit window, trajectory length and uncertainty before reporting a
  diffusion coefficient.
- `viscosity_from_stress(stress, ...)` and
  `thermal_conductivity_from_heat_flux(heat_flux, ...)` calculate Green–Kubo
  running integrals from microscopic observables supplied by the caller.
  MDkit does not automatically generate a complete stress tensor or heat-flux
  vector for every potential combination.
- `compare_integrators(...)` starts integrator comparisons from the same
  initial configuration and reports energy and trajectory diagnostics.

The scalar helpers in `mdkit.properties` calculate kinetic energy,
temperature, pressure, total momentum and center of mass. Temperature uses the
integrator's degrees-of-freedom convention when sampled by the engine.

## 7. Persistence and streaming I/O

- `save_system(system, path)` / `load_system(path)` store and recover particle
  state, charges, box size and topology in a compressed NumPy `.npz` archive.
- `save_result(result, path, extra_metadata=None)` /
  `load_result(path)` persist simulation observables and any saved trajectory
  arrays in `.npz` format. Metadata is JSON-encoded; values supplied in
  `extra_metadata` must be JSON-serializable.
- `StreamingTrajectoryWriter(path, n_frames, n_particles, dim, ...)` writes
  fixed-size `.npy` arrays incrementally. The JSON sidecar is marked incomplete
  as soon as the writer is created and becomes complete only after all frames
  are written and `close()` succeeds. `abort()` explicitly records an
  interrupted trajectory.
- `open_streaming_trajectory(path, mmap_mode="r")` opens completed arrays as
  `numpy.memmap` objects and validates the sidecar, dimensions and frame-time
  ordering. It rejects trajectories marked incomplete. The returned mapping
  can be passed to MSD/VACF routines without first loading all frames into RAM.

The conventional `.npz` result writer is compressed; the streaming `.npy`
format is uncompressed and designed for incremental disk-backed access.

## 8. Units

`UnitSystem(length_m=1.0, energy_j=1.0, mass_kg=1.0, charge_c=1.0,
temperature_k=1.0)` defines the SI scale represented by one simulation unit in
each base dimension. Use `UnitSystem.lennard_jones(epsilon_j, sigma_m,
mass_kg, charge_c=...)` or `UnitSystem.atomic_units()` for common conventions.
`scale_to_si(quantity)`, `to_si(value, quantity)` and `from_si(value,
quantity)` support length, area, volume, mass, charge, energy, time, frequency,
velocity, acceleration, force, pressure, temperature and mass density.

## 9. Optional plotting

Plotting helpers are available from `mdkit.visualization` and the root
`mdkit` namespace. Install the optional dependency with:

```bash
pip install "mdkit[plot]"
```

Plot helpers return Matplotlib `Axes` objects so they can be customized or
saved by the caller. They do not start an interactive display automatically.


## Anisotropic pressure control and NPH

### `AnisotropicMonteCarloBarostat`

```python
AnisotropicMonteCarloBarostat(
    target_stress,
    temperature,
    interval=25,
    max_strain=0.01,
    mode="diagonal",
    seed=None,
)
```

`target_stress` is either a scalar hydrostatic pressure or a symmetric 2x2/3x3
matrix. The `diagonal` mode samples independent logarithmic changes in the box
edge directions and requires a diagonal target tensor. The `flexible` mode
also proposes symmetric shear strains. A symmetric strain matrix `E` defines
`F = exp(E)`, which is applied to both particle positions and the box matrix.
The log acceptance includes the particle-coordinate Jacobian
`N * trace(E)`. The external work is integrated along the logarithmic-strain
path; for hydrostatic stress it is exactly `P * delta_volume`. The selected
cell measure is uniform in the independent logarithmic-strain components.

Both Monte Carlo barostats require an NVT integrator and a matching target
temperature. An accepted deformation is also applied to saved unwrapped
coordinates.

### `NPHIntegrator`

```python
NPHIntegrator(pressure, piston_mass=1000.0)
```

This integrator uses a reversible symmetric splitting of the isotropic
extended Hamiltonian

`H = K_peculiar + U + pressure * volume + p_eta**2 / (2 * piston_mass)`.

The cell shape is fixed and only its isotropic scale evolves. The system stores
peculiar velocities, while affine cell streaming is represented by the
log-volume coordinate. `SimulationResult.extended_energy` contains the
extended enthalpy; `SimulationResult.energy_drift()` uses that series when it
is available. The `piston_mass` and time step must be checked for each model.

### `pressure_tensor`

`pressure_tensor(system, potential, step=1e-5)` returns the instantaneous
kinetic plus virial pressure tensor. The configurational contribution is
calculated by central finite differences of the energy under symmetric affine
strains at fixed fractional coordinates. This works with pair, bonded and
mesh-based potentials, but requires two extra energy evaluations per
independent strain component. It is intended for diagnostics and barostat
tuning rather than high-frequency sampling in large simulations.

`SimulationEngine(..., sample_pressure_tensor=True)` stores the tensor in
`SimulationResult.pressure_tensor`. The default is `False`.
