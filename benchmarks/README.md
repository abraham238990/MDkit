# MDkit 1.0.0 benchmarks

The benchmark runner records the Python, NumPy and platform versions, warm-up
count, raw timing samples, median and minimum. Results are emitted as JSON so
they can be archived and compared across revisions.

```bash
# Direct blocked LJ versus a Verlet neighbor list
python benchmarks/run_benchmarks.py --mode pairs --sizes 3 4 5 --repeats 5 --warmup 2

# PME timing and energy changes as the mesh is refined
python benchmarks/run_benchmarks.py --mode pme --meshes 24 32 40 --repeats 3 --warmup 1

# Run both and save a machine-readable report
python benchmarks/run_benchmarks.py --mode all --output benchmark-results.json
```

For the pair benchmark, the script first checks that direct and neighbor-list
Lennard-Jones energies and forces agree within tight floating-point tolerances.
It then measures both paths and reports their median-time ratio. The PME
benchmark checks finiteness and reports the energy change from the preceding
mesh; that difference is a diagnostic, not a convergence certificate. Select
`alpha`, `real_cutoff` and mesh resolution together and verify convergence for
the system of interest.

These are microbenchmarks, not absolute performance guarantees. Timings depend
on CPU, memory, operating system, Python, NumPy, FFT backend, BLAS configuration
and particle distribution. Do not compare results collected under materially
different environments without recording those differences. The scripts do not
enforce universal timing thresholds.
