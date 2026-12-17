# MDkit 1.0.0 — scientific validation and recommended practice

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
4. **Periodic structures:** minimum-image displacement, cell-list neighbor
   lists, pair exclusions, topological 1–4 scaling and wrapped/unwrapped
   trajectories are tested.
5. **Electrostatics:** Ewald/PME energies, forces, virials, neutrality checks,
   reciprocal mesh behavior and topological corrections are compared against
   numerical derivatives or reference calculations.
6. **Ensemble controls:** NPT volume moves, acceptance/rejection state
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

### Pair cutoffs and neighbor lists

Keep all finite-range cutoffs compatible with the minimum-image condition.
For a shared `VerletNeighborList`, its cutoff must cover the largest cutoff of
all attached finite-range potentials. The skin controls rebuild frequency and
extra pair work; it is a performance parameter, not a physical cutoff. Compare
neighbor-list and direct results for a small configuration when changing
potentials or exclusions.

### Ewald and PME

The current implementations require 3D cubic neutral systems. Converge
`alpha`, `real_cutoff`, reciprocal truncation (Ewald) and mesh resolution
(PME) together. Compare energies, forces and virials as numerical parameters
are tightened. A finite PME result from one mesh is not evidence of
convergence. Validate topological exclusions and 1–4 scaling against a
reference calculation for the force field being studied.

### Diffusion and transport

Use equilibrated production trajectories long enough to resolve the diffusive
regime. MSD/VACF analysis assumes uniform frame spacing. Save velocities to
calculate VACF. For wrapped positions, frame-to-frame displacements must be
unambiguous; the safest option for fast motion is to save unwrapped positions
accumulated at every integration step. This still assumes that the true
single-step displacement is less than half the box length.

The Green–Kubo viscosity and thermal-conductivity routines integrate
correlations of stress and heat-flux arrays supplied by the caller. Confirm
that these observables have the correct microscopic definition, components,
normalization and units for the model. Long integration tails are noisy and
require uncertainty analysis; a visually flat running integral alone is not
sufficient.

## Known scope limits in 1.0.0

- Pairwise direct LJ/Coulomb paths remain quadratic in particle count. Blocked
  evaluation limits temporary memory, while neighbor lists reduce work for
  finite-range interactions in reasonably homogeneous systems. Dense clusters
  can still create many local candidate pairs.
- PME uses mesh assignment/interpolation and FFTs but currently supports only
  neutral, cubic 3D cells. PPPM, triclinic cells, neutralizing backgrounds and
  surface corrections are not included.
- NPT supports isotropic volume moves only. There is no anisotropic or flexible
  cell barostat and no NPH ensemble.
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
