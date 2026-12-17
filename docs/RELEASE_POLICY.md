# MDkit public API and release policy

## 1.0 series compatibility

The 1.0.0 release establishes the public API documented in
[`API_REFERENCE.md`](API_REFERENCE.md) and exported through `mdkit.__all__`.
The root-level names and their documented behavior are the preferred interface
for user scripts, tutorials and downstream projects.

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
4. Run small pair and PME benchmarks; archive JSON output with environment
   metadata when publishing performance claims.
5. Execute representative examples and review documentation/limitations.
6. Build and inspect the source distribution and wheel in the release
   environment.

Benchmarks are diagnostic rather than pass/fail gates. Timing results must be
reported with hardware and software context and must not be presented as
universal speedups.
