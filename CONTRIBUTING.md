# Contributing to MDkit

Thank you for considering a contribution. MDkit is a Python/NumPy project
focused on transparent implementations of classical molecular-dynamics
algorithms.

## Development setup

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Before submitting a change

- Add or update tests for changed numerical behavior and input validation.
- For a new force or observable, validate analytical expressions against
  finite differences or a suitable independent reference.
- Preserve deterministic seeds in tests; stochastic methods should be tested
  statistically and with tolerances rather than exact trajectories unless
  testing seeded reproducibility itself.
- Run `ruff check .` and `python -m pytest -q` from the repository root.
- Update the README or API reference when public behavior changes, and update
  `CHANGELOG.md` for user-visible changes.
- Do not describe a benchmark as a general speedup without reporting system
  size, software versions, hardware and raw measurement context.

## Public API changes

Treat names in `mdkit.__all__` and the API reference as stable. Avoid exposing
internal implementation details merely for convenience. Discuss compatibility
before removing or changing a public symbol.

## Scientific scope

New features should state their physical assumptions, units, supported
boundary conditions and known limitations. Numerical tests are required for
forces, virials, ensemble behavior and trajectory analysis where applicable.
