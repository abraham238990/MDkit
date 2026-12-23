# MDkit 1.5.0 — scientific validation and recommended practice

MDkit is intended for learning, prototyping and validation of classical
molecular-dynamics algorithms on simple and small-to-medium systems. Passing
the tests means that the tested implementations satisfy the included
regression and numerical checks; it is not a certification of a force field or
of every possible simulation protocol.

## Validation layers

The automated test suite is organized around the following properties:

1. **Input and state integrity:** array dimensions, finite values, positive
   masses, box dimensions, topology indices and parameter constraints.
2. **Potential derivatives:** numerical finite differences of energies are
   compared with analytical forces for pair and bonded potentials.
3. **Integrator behavior:** harmonic oscillators, free-particle motion,
   energy drift, deterministic reproducibility and stochastic thermostat
   statistics are checked.
4. **Periodic structures:** orthorhombic and triclinic wrapping, exact nearest
   lattice images, unique-image cutoffs, cell-list neighbor pairs, pair
   exclusions, topological 1–4 scaling and wrapped/unwrapped trajectories are
   tested.
5. **Electrostatics:** direct Ewald is used as the reference for PME and PPPM
   energies and forces in orthorhombic and triclinic cells. Mesh refinement,
   Ewald reciprocal truncation, background terms, surface corrections,
   finite-difference forces and uniform-scaling virials are checked.
6. **Ensemble controls:** isotropic and anisotropic NPT moves, stress tensors, NPH extended-enthalpy drift
   restoration, thermostat metadata and reproducibility are checked.
7. **Analysis and persistence:** RDF, MSD, VACF, diffusion estimates,
   Green–Kubo integrals, `.npz` round trips and streamed `.npy` integrity are
   tested.

Run the suite from the repository root:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check .
```

The project configures pytest to add `src/` to the import path, so source-tree
tests can also be collected before an editable installation. CI runs the same
install, lint and test commands on the supported Python-version matrix.

## Recommended simulation checks

### NVE

Start with a small time step and verify that total energy remains bounded over
the production interval. Repeat with a smaller `dt`; a meaningful improvement
in energy conservation is a useful stability check. For bonded systems, use
the stiffest vibrational frequency to choose the time step, and heed the
engine's high-frequency warning.

### NVT

Do not judge a thermostat only by whether the mean temperature equals the
target. Inspect kinetic-energy and velocity-component distributions, their
fluctuations, equilibration and correlation times. Langevin BAOAB is
stochastic; repeat independent seeds when estimating uncertainties. A
single-chain Nosé–Hoover thermostat may not adequately sample small or nearly
harmonic systems.

### NPT

The Monte Carlo barostat is isotropic. Check volume and density time series,
acceptance rate, sensitivity to `max_log_volume_change` and proposal interval,
and whether the sampled averages are stable under longer runs. Instantaneous
pressure is not constrained to the target value.

### Periodic cells, cutoffs and neighbor lists

The columns of `system.box_matrix` are the lattice vectors. `box_size` can
still be a scalar for the original square/cubic case; use a vector for an
orthorhombic cell or a matrix for a triclinic cell. The minimum-image
calculation searches for the nearest lattice image in Cartesian space.

Keep finite-range cutoffs below the unique-image radius, which is half the
shortest nonzero lattice-vector length. For a cubic cell this is `L/2`; for a
triclinic cell it depends on the complete lattice. A shared `VerletNeighborList`
must cover the largest cutoff of its attached potentials, including the skin.
When interactions use different cutoffs, `NeighborListManager` can hold
separate lists by interaction label. The default adaptive rebuild rule checks
the sum of the two largest particle displacements; `adaptive=False` restores
the more conservative historical condition based on twice the largest
displacement. The skin controls rebuild frequency and extra pair work; it is
not a physical cutoff. Compare neighbor-list and direct results for a small
configuration when changing a potential, cell geometry or exclusion rule.

### Ewald, PME and PPPM

All three methods accept 3D orthorhombic and triclinic cells. Ewald evaluates
the reciprocal sum directly and is useful as a reference for the mesh methods.
For PME and PPPM, compare at least two mesh resolutions. For Ewald, increase
`kmax` and check the real-space cutoff. `alpha`, `real_cutoff`, reciprocal
truncation and mesh resolution must be considered together; changing `alpha`
shifts work between the real and reciprocal sums. Compare energies, forces and
virials, not just the total energy. The benchmark
`benchmarks/bench_electrostatics_convergence.py` records mesh and Ewald
parameter sweeps for orthorhombic and triclinic cells.

A net-charged cell raises an error unless `neutralizing_background=True` is
set. This adds a uniform jellium correction and does not add forces to the
particles. It changes the physical model; it does not replace explicit
counterions. `surface_dielectric="tin-foil"` is the default and adds no surface
term. A finite positive dielectric adds the spherical-boundary dipole term and
requires zero total charge. The implemented surface formula is not a general
shape correction for slabs or arbitrary sample geometries.

PPPM uses spectral `ik` differentiation to obtain mesh forces, while PME
differentiates the discretized mesh energy with respect to particle assignment
weights. Small differences between their forces are expected at finite mesh
resolution and should decrease as the mesh is refined. Validate topological
exclusions and 1–4 scaling against a reference calculation for the force field
being studied.

### Diffusion and transport

Use equilibrated production trajectories long enough to resolve the diffusive
regime. MSD/VACF analysis assumes uniform frame spacing. Save velocities to
calculate VACF. For wrapped positions, frame-to-frame displacements must be
unambiguous; the safest option for fast motion is to save unwrapped positions
accumulated at every integration step. This still assumes that the true
single-step displacement is smaller than the unique-image radius of the cell.

The Green–Kubo viscosity and thermal-conductivity routines integrate
correlations of stress and heat-flux arrays supplied by the caller. Confirm
that these observables have the correct microscopic definition, components,
normalization and units for the model. Long integration tails are noisy and
require uncertainty analysis; a visually flat running integral alone is not
sufficient.

## Known scope limits in 1.5.0

- Pairwise direct LJ/Coulomb paths remain quadratic in particle count. Blocked
  evaluation limits temporary memory. For finite-range interactions, linked
  cells approach O(N + K) construction for homogeneous systems, where K is
  the number of candidate pairs. A dense cluster can still make K quadratic;
  chunking bounds temporary arrays but cannot remove the cost of real nearby
  pairs.
- Ewald, PME and PPPM support 3D orthorhombic and triclinic cells. Non-neutral
  cells use an optional uniform background. The available finite-dielectric
  surface correction assumes a spherical macroscopic boundary and requires a
  neutral cell. The implementation is a NumPy reference path, not a tuned
  replacement for production electrostatics in large MD engines.
- Isotropic NPT and anisotropic Monte Carlo NPT are available. The flexible
  mode samples symmetric shear strains, but it is not a deterministic
  Parrinello-Rahman cell integrator. NPH is currently isotropic and preserves
  cell shape; anisotropic NPH is not implemented.
- Bonded interactions are harmonic bonds, Morse bonds, harmonic angles,
  periodic proper torsions and harmonic impropers. There are no SHAKE/RATTLE
  constraints, rigid molecules, Urey–Bradley, Ryckaert–Bellemans or CMAP terms,
  reactive bonds or automatic parameter assignment by residue/type.
- `ForceField` handles atom types, masses, charges and heterogeneous LJ
  parameters. It is not a complete AMBER/CHARMM/OPLS implementation and does
  not read ITP, TOP, PRMTOP or PSF files.
- Morse bonds use fixed topology; bond breaking and formation are not
  implemented.
- The unit system performs explicit conversions, but each physical parameter
  is not automatically unit-tagged by the simulation engine.
- Green–Kubo transport observables are user-supplied. Automatic stress/heat
  flux construction, streaming correlation analysis, collective diffusion,
  dynamic structure factors and non-equilibrium flow are outside the current
  release.
- Extremely skewed lattice representations may exceed the bounded exact-image
  search. Use a reduced equivalent lattice basis for such cells.
- There is no GPU or distributed-memory backend. The implementation is
  Python/NumPy based and targeted at small-to-medium systems and algorithm
  development.

## Interpreting reproducibility

A fixed random seed makes the corresponding random stream reproducible in a
given software/hardware environment. It does not guarantee bitwise-identical
floating-point trajectories across all NumPy, FFT, BLAS or CPU implementations.
For stochastic and NPT observables, use independent seeds and estimate
uncertainty from blocks or replicate trajectories rather than comparing one
trajectory point by point.


### Directional stress and flexible-cell proposals

`pressure_tensor()` evaluates the kinetic tensor directly and estimates the
virial tensor by central finite differences under symmetric affine strain at
fixed fractional coordinates. For a symmetric strain basis `S_ab`, the
configurational component is `W_ab = -dU/dε_ab`. The trace is checked against
the scalar virial pressure, which is a useful consistency test for existing
potentials. This route is deliberately optional because it requires two
potential evaluations per independent strain component.

`AnisotropicMonteCarloBarostat` proposes a symmetric logarithmic strain `E`
and applies `F = exp(E)` to the cell and coordinates. For the selected cell
measure (uniform in independent logarithmic-strain components), the
configurational Jacobian contributes `N trace(E)` to the log acceptance.
The external stress work is integrated along the path `F(s) = exp(s E)`;
for hydrostatic stress the expression reduces exactly to `P delta_V`. The
`diagonal` mode changes edge lengths independently. The `flexible` mode also
changes cell angles through shear. These are Monte Carlo NPT proposals, not
the equations of motion of a Parrinello-Rahman cell matrix.

### NPH

`NPHIntegrator` uses the isotropic extended Hamiltonian

`H = K_peculiar + U + P_ext V + p_eta^2/(2W)`.

A symmetric A-B-C-B-A split advances particle coordinates, potential forces
and the logarithmic cell scale. The cell shape remains fixed. The primary
regression check measures drift in `SimulationResult.extended_energy` while
varying the time step. A small drift in a short test is a numerical check, not
proof of ensemble correctness for every potential; users should repeat the
convergence study for their system and piston mass.

The included NPH convergence benchmark uses 27 Lennard-Jones particles at density 0.2, piston mass 1000 and a common physical duration of 0.02. Its maximum relative extended-enthalpy drift decreases from about `2.89e-9` at `dt=1e-3` to `7.22e-10` at `dt=5e-4`; the full raw data are in `benchmarks/ensembles_v140.json`. This short case is a regression check, not a universal error bound.

The v1.4.0 test group checks: (1) trace consistency of the pressure tensor,
(2) orthorhombic axis changes in diagonal mode, (3) shear generation in
flexible mode, (4) NPH extended-enthalpy drift, and (5) persistence of the new
result arrays.


## Geometry constraints and bonded terms in v1.5.0

`Topology.add_constraint(i, j, length)` stores a fixed pair distance. The
`SHAKE` position projection uses sequential mass-weighted corrections after
the coordinate drift; `RATTLE` projects the half-step and final velocities
onto the tangent space of the constraint manifold. `ConstrainedVelocityVerlet`
combines these steps with Velocity Verlet and prepares the initial state before
the first force calculation. Constraint residuals are measured relative to
the target squared distances; a failed iterative solve raises
`ConstraintConvergenceError` instead of silently accepting an unconverged
configuration.

`Topology.add_rigid_molecule(indices, system)` builds independent distance
constraints from the reference configuration. The first three particles must
be non-collinear. It stores 3N-6 constraints for a nonlinear 3D group or
2N-3 for a non-collinear 2D group. It obtains local coordinates using the
system's minimum-image convention, so molecules must fit inside the unique
image region. The helper adds kinematic constraints only; it does not add
chemical connectivity edges for non-bonded exclusions. Add the appropriate
bond graph separately when required by the model.

The Urey--Bradley 1--3 term is
`U_UB = 0.5*k_UB*(r_13-r_UB)**2`; it is a separate potential and is
combined with `HarmonicAngle` when both contributions are desired. The
Ryckaert--Bellemans term uses
`U(phi) = sum(C_n*cos(phi-pi)**n, n=0..5)`. Coefficient conventions differ
between force-field packages; check the torsion angle definition and units
when transferring parameters. New force implementations are checked against
central finite differences.

The v1.5.0 test group checks SHAKE distance residuals, RATTLE radial
velocities, constrained NVE energy drift, independent rigid-group constraints,
`.npz` round-trips, and finite-difference forces for Urey--Bradley and
Ryckaert--Bellemans terms. These tests verify the implemented paths, not the
validity of arbitrary external force-field parameter files.
