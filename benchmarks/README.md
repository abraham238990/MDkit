# MDkit 1.2.0 benchmarks

Os scripts registram ambiente, parâmetros, amostras de tempo e resultados em
JSON. Os valores servem para comparar execuções feitas em condições próximas;
não são limites de desempenho que valham para qualquer computador.

```bash
# Comparar avaliação direta de pares e lista de Verlet
python benchmarks/run_benchmarks.py --mode pairs --sizes 3 4 5 --repeats 5 --warmup 2

# Medir PME para diferentes resoluções de malha
python benchmarks/run_benchmarks.py --mode pme --meshes 24 32 40 --repeats 3 --warmup 1

# Medir construção e reutilização das Cell Lists em vários N e densidades
python benchmarks/bench_neighbor_list_scaling.py \
    --sizes 128 256 512 1024 --densities 0.25 0.6 0.9 --repeats 5 \
    --output neighbor-scaling.json

# Executar os benchmarks já existentes de pares e PME
python benchmarks/run_benchmarks.py --mode all --output benchmark-results.json
```

O benchmark de escalabilidade cria distribuições aleatórias homogêneas em
caixas cúbicas. Para cada combinação de N e densidade, registra o tempo de
construção, o custo de uma consulta sem reconstrução, a quantidade de pares,
o número de candidatos avaliados, a ocupação máxima de uma célula e a divisão
da caixa em células. O script não compara tempos contra um limite fixo. Em uma
amostra pequena, ruído do sistema operacional e da alocação de memória pode
ser maior que a diferença entre duas implementações.

Para uma distribuição homogênea e densidade constante, o trabalho esperado da
busca de vizinhos cresce aproximadamente com O(N + K), onde K é o número de
pares candidatos que precisam ser armazenados. Em regiões muito densas, K pode
crescer até O(N²). Esse caso deve aparecer nos resultados; não deve ser
interpretado como uma falha do algoritmo.

No benchmark de pares, o script confere antes que as energias e forças do
Lennard-Jones direto e com lista concordam dentro de tolerâncias numéricas. O
benchmark PME verifica valores finitos e registra a variação de energia entre
malhas, que é apenas um diagnóstico de convergência.


## Ewald / PME / PPPM convergence

Run `python benchmarks/bench_electrostatics_convergence.py` to compare PME
and PPPM meshes against direct Ewald in orthorhombic and triclinic cells. The
script also records direct-Ewald `kmax` and real-cutoff sweeps. It writes
`benchmarks/electrostatics_convergence.json` with parameters, numerical
errors, runtimes and environment metadata. Runtime values are specific to the
machine; the useful comparison is how energy and force errors change as the
numerical resolution is tightened.

## v1.4.0: pressure tensor and variable-cell ensembles

Run `python benchmarks/bench_ensembles_v140.py` from the repository root.
The script measures the optional finite-strain pressure tensor for two system
sizes and checks NPH extended-enthalpy drift at three time steps. It writes the
raw environment and measurements to `benchmarks/ensembles_v140.json`.
The pressure-tensor timing includes two extra energy evaluations for each
independent strain component. NPH drift should be compared across time steps
for the same system and piston mass; it is not a universal accuracy threshold.


## v1.5.0: geometric constraints and bonded terms

Run `python benchmarks/bench_constraints_v150.py` to compare constrained NVE
energy drift at decreasing time steps for a rigid two-particle rotor. The
benchmark reports constraint-length error, radial-velocity residual and
relative energy drift. It is a compact algorithm regression case; it is not a
performance comparison with a production MD engine. The unit tests also check
Urey--Bradley and Ryckaert--Bellemans forces against central finite
differences.
