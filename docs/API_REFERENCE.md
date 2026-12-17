# MDkit 1.0.0 — API reference

This document describes the supported public interface for the 1.0 series. The
same interface is available from the `mdkit` namespace and, where useful, from
its corresponding subpackages (`mdkit.system`, `mdkit.potentials`,
`mdkit.integrators`, `mdkit.simulation`, `mdkit.analysis`, `mdkit.io`,
`mdkit.properties` and `mdkit.visualization`).

## 1. Units and conventions

Unless a different convention is explicitly supplied by the user, simulation
quantities use reduced Lennard-Jones units:

\[
\varepsilon = \sigma = m = k_B = 1.
\]

The code does not attach dimensional units to individual parameters. All
masses, lengths, energies, charges, temperatures, times and electrostatic
constants in a calculation must therefore use one internally consistent unit
system. `UnitSystem` converts numerical values between a chosen simulation
scale and SI; it does not modify a running simulation automatically.

Particle systems use a scalar `box_size`: periodic cells are square in 2D and
cubic in 3D. Coordinates are wrapped into `[0, box_size)`, and pair
separations use the minimum-image convention. General orthorhombic and
triclinic cells are not part of the 1.0 API.

## 2. Stable root-level imports

The following names are exported by `mdkit` and listed in `mdkit.__all__`:

| Group | Public names |
| --- | --- |
| System and topology | `ParticleSystem`, `Topology`, `VerletNeighborList` |
| Potentials | `Potential`, `PotentialResult`, `CompositePotential`, `IdealGas`, `LennardJones`, `Coulomb`, `Morse`, `HarmonicBond`, `MorseBond`, `HarmonicAngle`, `PeriodicTorsion`, `HarmonicImproper`, `Ewald`, `ParticleMeshEwald` |
| Potential aliases | `CoulombPotential`, `EwaldSummation`, `PME` |
| Atom types | `AtomType`, `ForceField` |
| Integrators | `Integrator`, `EulerCromer`, `PositionVerlet`, `Verlet`, `Leapfrog`, `VelocityVerlet`, `Langevin`, `LangevinBAOAB`, `NoseHoover` |
| Simulation | `SimulationEngine`, `SimulationResult`, `MonteCarloBarostat` |
| Analysis | `radial_distribution`, `mean_squared_displacement`, `unwrap_trajectory`, `velocity_autocorrelation`, `diffusion_coefficient`, `diffusion_from_msd`, `diffusion_from_vacf`, `DiffusionEstimate`, `green_kubo_autocorrelation`, `green_kubo_running_integral`, `viscosity_from_stress`, `thermal_conductivity_from_heat_flux`, `compare_integrators`, `IntegratorComparison`, molecular-geometry and Maxwell-Boltzmann helpers |
| Properties | `kinetic_energy`, `temperature`, `pressure`, `total_momentum`, `center_of_mass` |
| I/O | `save_system`, `load_system`, `save_result`, `load_result`, `StreamingTrajectoryWriter`, `open_streaming_trajectory` |
| Plotting | `plot_energy`, `plot_temperature`, `plot_rdf`, `plot_msd`, `plot_vacf`, `plot_green_kubo_integral`, and integrator/velocity plotting helpers |
| Units | `UnitSystem` |

`__version__` returns the installed package version. Plotting functions are
importable without Matplotlib installed; Matplotlib is needed only when a plot
is actually created. Install it with `pip install "mdkit[plot]"`.

## 3. Particle systems and topology

### `ParticleSystem`

```python
ParticleSystem(positions, velocities, masses, box_size, topology=None, charges=None)
```

`positions` and `velocities` must be finite arrays of shape `(N, 2)` or
`(N, 3)`. `masses` must contain `N` finite positive values. `charges` is
optional and defaults to zero. The topology, when supplied, must be a
`Topology` and may not refer to particle indices outside the system.

Useful properties are `n_particles`, `dim`, `volume`, `density` and
`degrees_of_freedom`. Methods include `copy()`, `wrap()`, `minimum_image(dr)`
and `remove_com_velocity()`.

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
topology.add_angle(i, j, k, force_constant=None, theta0=None)
topology.add_dihedral(i, j, k, l, force_constant=None,
                      multiplicity=1, phase=0.0)
topology.add_improper(i, j, k, l, force_constant=None, phi0=0.0)
```

Angular quantities are in radians. A `None` bonded parameter means that the
corresponding potential-level default is used. The topology also offers chain
and ring constructors, graph-distance exclusions, molecular connected
components, copying and dictionary serialization. Connectivity is static:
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

`VerletNeighborList(cutoff, skin)` can be shared by finite-range pair
potentials. It stores candidates out to `cutoff + skin` and rebuilds after a
particle displacement exceeds half the skin. Every potential using the list
must have a cutoff no larger than the list cutoff. The neighbor-list radius
must not exceed half the box edge.

### Bonded potentials

`HarmonicBond`, `MorseBond`, `HarmonicAngle`, `PeriodicTorsion` and
`HarmonicImproper` read connectivity and optional per-term parameters from the
system topology. Bonded parameters can be supplied as defaults to the
potential or stored term by term in `Topology`. The force field does not infer
these bonded terms automatically.

### Ewald and PME

`Ewald(alpha=0.3, real_cutoff=4.5, kmax=5, ...)` evaluates explicit real- and
reciprocal-space sums and is useful as a reference. `ParticleMeshEwald(alpha=0.3,
real_cutoff=4.5, mesh=32, order=4, ...)` uses B-spline charge assignment and
3D FFTs. `PME` is an alias for `ParticleMeshEwald`.

In 1.0.0, Ewald and PME require a neutral, 3D cubic periodic system. Choose and
converge `alpha`, `real_cutoff` and (for PME) mesh resolution together. The
implementations do not provide a neutralizing background, surface correction,
or triclinic-cell support. Topological 1–2/1–3 exclusions and optional 1–4
scaling are applied through analytic pair corrections. These are not
substitutes for validating the parameters of the chosen force field.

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

`SimulationEngine(system, potential, integrator=None, dt=0.005, barostat=None)`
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
integration-step displacement is smaller than half the box edge; reduce the
time step when that condition is not satisfied.

`SimulationResult` contains `time`, `kinetic`, `potential`, `temperature`,
`pressure`, `momentum`, `metadata`, and optional `trajectory`, `velocities`,
`frame_times`, `unwrapped_trajectory` and `volumes`. `total` returns kinetic
plus potential energy; `energy_drift()` reports the maximum relative energy
deviation using a safe initial-energy scale.

Integrators declare the ensemble convention used by the engine:

- `EulerCromer`, `PositionVerlet`/`Verlet`, `Leapfrog` and `VelocityVerlet`
  are deterministic NVE integrators.
- `LangevinBAOAB` (alias `Langevin`) uses stochastic BAOAB dynamics and reports
  NVT. Set a seed for reproducible random numbers.
- `NoseHoover` implements a single-thermostat-degree-of-freedom Nosé–Hoover
  method and reports NVT. It may be non-ergodic for small or nearly harmonic
  systems; it is not a Nosé–Hoover chain implementation.

`MonteCarloBarostat(pressure, temperature, interval=25,
max_log_volume_change=0.02, seed=None)` can be attached to an NVT integrator
to obtain isotropic NPT sampling. It proposes volume moves symmetrically in
`ln(V)` and uses a Metropolis criterion. The box remains square/cubic and the
barostat does not control directional stresses. Instantaneous pressure and
volume fluctuate; the target pressure is an ensemble parameter, not a fixed
instantaneous value.

## 6. Analysis and physical properties

Analysis functions accept NumPy arrays or the result/mapping objects described
by their docstrings. The most-used functions are:

- `radial_distribution(trajectory, box_size, n_bins=100, r_max=None)` returns
  the radial-bin centers and `g(r)` for 2D or 3D trajectories.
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
