# MDkit public API and release policy

## 1.x series compatibility

The 1.0.0 release established the public API documented in
[`API_REFERENCE.md`](API_REFERENCE.md) and exported through `mdkit.__all__`.
The root-level names and their documented behavior are the preferred interface
for user scripts, tutorials and downstream projects.

The 1.1.0 release adds general periodic-cell geometry while keeping the
original scalar `box_size` calls valid. For non-cubic cells, `box_size` returns
the full matrix; new code should use `box_matrix` explicitly.

The 1.2.0 release improves the construction and update rules for Verlet
neighbor lists. `VerletNeighborList(cutoff, skin)` remains valid, and the
`NeighborListManager` is an optional way to keep separate lists for different
interaction classes and cutoffs.

The 1.3.0 release adds PPPM and configurable electrostatic corrections. The 1.4.0 release adds anisotropic Monte Carlo NPT, flexible-cell strain proposals, pressure-tensor diagnostics and an isotropic extended-Hamiltonian NPH integrator. The 1.5.0 release adds SHAKE/RATTLE distance constraints for constrained NVE Velocity Verlet, rigid-group builders, Urey--Bradley and Ryckaert--Bellemans bonded terms.
Existing Ewald and PME calls keep their defaults, and PPPM uses the same
conventions: net charge is rejected and conducting (tin-foil) boundaries add
no surface term. The neutralizing
background and finite-dielectric surface correction must be requested through
explicit constructor arguments.

Within the 1.x series:

- Existing public names will not be removed or renamed in a minor release.
- A behavior-changing API adjustment will be announced in the changelog and,
  when feasible, introduced through a deprecation period before removal.
- New functionality may be added without changing existing call signatures
  incompatibly.
- Bug fixes may change numerical results when the previous behavior was
  incorrect; such changes will be documented.
- Internal modules, private attributes (names beginning with `_`) and
  undocumented implementation details are not covered by the compatibility
  promise.

A future major release may revise APIs that cannot be maintained safely or
consistently. The changelog will identify compatibility-impacting changes.

## Version sources

The package version is defined in `pyproject.toml` and mirrored in `VERSION`
and `mdkit.__version__`. All three values must be updated together for a
release. Simulation-result and streamed-trajectory metadata record the package
version that created the data.

## Release checklist

Before tagging a release:

1. Update version metadata and changelog.
2. Run `ruff check .` and `python -m pytest -q` in a clean environment.
3. Install the package with `pip install -e ".[dev]"` and verify root-level
   public imports.
4. Run small pair, PME and PPPM benchmarks; archive JSON output with environment
   metadata when publishing performance claims.
5. Execute representative examples and review documentation/limitations.
6. Build and inspect the source distribution and wheel in the release
   environment.

Benchmarks are diagnostic rather than pass/fail gates. Timing results must be
reported with hardware and software context and must not be presented as
universal speedups.
