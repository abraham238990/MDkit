## [1.5.0] - 2026-12-23

### Added
- `Topology.add_constraint(i, j, length)` para armazenar restrições de distância com validação de índices e comprimentos.
- `Topology.add_rigid_molecule(indices, system)` gera conjuntos independentes de distâncias para grupos rígidos não colineares: 3N-6 vínculos em 3D e 2N-3 em 2D.
- Projetores `SHAKE` para posições e `RATTLE` para velocidades, com correções ponderadas pelas massas, tolerância configurável e erro explícito quando a convergência falha.
- `ConstrainedVelocityVerlet`, integrador NVE que aplica RATTLE antes do drift, SHAKE após o drift e RATTLE após o segundo meio-passo de velocidade. A configuração inicial também é projetada.
- `Topology.add_angle(..., ub_force_constant=..., ub_distance=...)` e potencial `UreyBradley` para o termo harmônico de distância 1--3.
- `Topology.add_rb_dihedral(..., coefficients=[C0, ..., C5])` e potencial `RyckaertBellemans`, usando a convenção `sum(C_n*cos(phi-pi)**n)`.
- Persistência de restrições, parâmetros Urey--Bradley e coeficientes Ryckaert--Bellemans em `.npz`, mantendo leitura de arquivos anteriores.
- Metadados com número de restrições e diedros RB, exemplo `examples/24_constraints_urey_rb.py`, benchmark de convergência `benchmarks/bench_constraints_v150.py` e testes de forças por diferenças finitas.

### Changed
- O motor chama `prepare(system)` quando o integrador oferece essa etapa, antes da primeira avaliação de forças; o comportamento dos integradores existentes permanece inalterado.
- O grau de liberdade usado para a temperatura em `ConstrainedVelocityVerlet` é reduzido pelo número de restrições independentes.
- `SimulationEngine` agora avança o relógio em todos os passos, inclusive sem barostato; isso corrige o tempo final registrado em trajetórias NVE/NVT sem barostato.
- README, referência da API, guia de validação, política de release e instruções de benchmark atualizados para v1.5.0.

### Compatibility and scope
- Sistemas sem restrições continuam usando os integradores anteriores sem mudanças.
- Os novos campos de topologia são opcionais ao ler arquivos `.npz` antigos; topologias antigas permanecem válidas.
- SHAKE/RATTLE está disponível nesta versão por `ConstrainedVelocityVerlet` em NVE. A integração com Langevin, Nosé--Hoover, NPT Monte Carlo e NPH não está implementada e não deve ser presumida.
- Grupos rígidos precisam ser não colineares, caber na região de imagem única e usar uma geometria de referência coerente. O gerador constrói restrições independentes; restrições adicionais manuais podem ser redundantes e prejudicar a convergência.
- A convenção de ângulo de Ryckaert--Bellemans deve ser conferida ao importar coeficientes de outros programas/campos de força.

# Changelog

## [1.4.0] - 2026-12-23

### Added
- `AnisotropicMonteCarloBarostat` para NPT com tensor de tensão externo, modo `diagonal` para comprimentos independentes e modo `flexible` para deformações simétricas com cisalhamento.
- Trabalho externo integrado ao longo da deformação logarítmica e jacobiano configuracional `N * trace(E)`; para tensão hidrostática, o trabalho reduz exatamente a `P * delta_volume`.
- `pressure_tensor()` calcula o tensor cinético e o virial por diferenças finitas de energia sob deformações afins. `SimulationEngine(sample_pressure_tensor=True)` permite armazenar o resultado por amostra.
- `NPHIntegrator` com divisão reversível A-B-C-B-A do Hamiltoniano estendido isotrópico; a entalpia estendida é registrada em `SimulationResult.extended_energy`.
- `SimulationResult.box_matrices` armazena a matriz da caixa em cada amostra, inclusive em NPT anisotrópico e NPH; os novos arrays são persistidos em `.npz`.
- Exemplos `examples/23_anisotropic_npt_nph.py`, benchmark `benchmarks/bench_ensembles_v140.py` e testes de deformação, tensão tensorial, persistência e conservação da entalpia estendida.

### Changed
- A atualização de coordenadas não embrulhadas aplica a deformação afim feita pelo integrador ou pelo barostato antes de acumular o deslocamento das partículas.
- `SimulationResult.energy_drift()` usa a entalpia estendida quando o resultado vem de uma simulação NPH.
- README, referência da API, guia de validação, política de release e instruções dos benchmarks atualizados para v1.4.0.

### Compatibility
- O `MonteCarloBarostat` isotrópico e os integradores anteriores permanecem disponíveis sem mudança de assinatura.
- `sample_pressure_tensor` é opcional e vem desativado por padrão. A leitura de resultados `.npz` antigos permanece compatível; `box_matrices`, `pressure_tensor` e `extended_energy` são opcionais na leitura.
- O NPT flexível desta versão é Monte Carlo e usa medida uniforme nos componentes independentes da deformação logarítmica. Não corresponde a um barostato dinâmico de Parrinello–Rahman.
- O NPH implementado é isotrópico e preserva a forma da caixa. NPH anisotrópico e NPT determinístico de célula flexível permanecem fora do escopo desta versão.

## [1.3.0] - 2026-12-20

### Added
- Classe `PPPM` (`ParticleParticleParticleMesh`), com diferenciação espectral `ik` da parte recíproca e interpolação B-spline das forças.
- `neutralizing_background=True` em Ewald, PME e PPPM, com o termo de energia do fundo uniforme para células com carga líquida.
- `surface_dielectric` em Ewald, PME e PPPM. O padrão `"tin-foil"` mantém o termo de superfície desligado; `"vacuum"` e permissividades positivas ativam a correção dipolar para fronteira esférica.
- Testes de PME e PPPM em caixas ortorrômbicas e triclínicas, refinamento de malha, convergência de `kmax`, correções de fundo e superfície, forças por diferenças finitas e viriais por escalonamento uniforme.
- Exemplo `examples/22_pme_pppm_ewald_comparison.py` e benchmark `benchmarks/bench_electrostatics_convergence.py`.

### Changed
- A documentação passa a descrever a escolha de fronteira eletrostática, as condições para usar fundo neutralizante e a convergência de Ewald/PME/PPPM.
- Referência da API, guia de validação e metadados de pacote atualizados para `1.3.0`.

### Compatibility
- Os novos argumentos de Ewald, PME e PPPM são opcionais. O comportamento padrão continua exigindo carga líquida nula e usando fronteira condutora (`surface_dielectric="tin-foil"`).
- A API `PME` / `ParticleMeshEwald` foi mantida. `PPPM` e `ParticleParticleParticleMesh` são novos nomes públicos.
- Arquivos `.npz` e `.npy` anteriores continuam usando os formatos existentes.

## [1.2.0] - 2026-12-20

### Added
- `NeighborListManager` cria e reutiliza listas de Verlet independentes por classe de interação, cutoff e skin.
- `VerletNeighborList` aceita `adaptive` e `max_pairs_per_chunk`; a atualização adaptativa usa a soma dos dois maiores deslocamentos desde a última construção.
- Contadores de diagnóstico para deslocamentos, verificações de candidatos, ocupação das células, quantidade de pares e reconstruções.
- Benchmark `benchmarks/bench_neighbor_list_scaling.py` para comparar contagem de partículas e densidades, com saída JSON e registro do ambiente.
- Testes de regressão para células densas, blocos limitados, caixas triclínicas, unicidade de pares, atualização adaptativa e listas independentes por interação.

### Changed
- A construção de candidatos percorre cada par de células uma única vez e remove a deduplicação global com `numpy.unique`.
- Produtos cartesianos entre células são gerados em blocos; pares dentro da mesma célula são percorridos por linhas triangulares e também respeitam o limite de bloco.
- O critério padrão de reconstrução usa `d_max1 + d_max2 <= skin`, onde `d_max1` e `d_max2` são os dois maiores deslocamentos. `adaptive=False` mantém o critério conservador anterior.
- Documentação atualizada para explicar a complexidade em função de $N$ e do número de pares candidatos $K$, inclusive o pior caso em agrupamentos densos.

### Compatibility
- A API de `VerletNeighborList(cutoff, skin)` e o argumento `neighbor_list` dos potenciais continuam válidos.
- O compartilhamento manual de uma lista única entre potenciais continua disponível; o gerenciador é opcional.
- `adaptive=False` permite manter o critério de reconstrução usado na v1.1.0.

## [1.1.0] - 2026-12-20

### Added
- `ParticleSystem` aceita caixas quadradas/cúbicas legadas, vetores de comprimentos ortorrômbicos e matrizes de rede para células inclinadas.
- Propriedades `box_matrix`, `box_lengths`, `cell_heights`, `minimum_image_radius` e `is_orthorhombic`, além de `set_box()` e `fractional_positions()`.
- Wrapping em coordenadas fracionárias e imagem mínima que procura a imagem cartesiana mais próxima em células triclínicas.
- Listas de vizinhos por células em coordenadas fracionárias, com alturas da célula e validação do raio de imagem única.
- Suporte de Ewald e PME para caixas 3D ortorrômbicas e triclínicas, incluindo vetores recíprocos e transformação das forças PME.
- Salvamento da matriz da caixa em `.npz`, mantendo a leitura de sistemas antigos com `box_size` escalar.
- Testes de wrapping, imagem mínima, translações de rede, listas de vizinhos, RDF, serialização e forças PME em células gerais.

### Changed
- Limites de corte em potenciais de pares, potenciais ligados, Ewald e PME agora usam metade do menor vetor de rede não nulo. Para caixas cúbicas, o valor continua sendo `L/2`.
- `radial_distribution()` aceita matriz de caixa e usa o volume determinante e o raio de imagem única.
- O barostato NPT isotrópico escala todos os vetores de rede pelo mesmo fator, preservando a forma da célula.
- Documentação principal atualizada para a API e as geometrias da v1.1.0.

### Compatibility
- Chamadas antigas com `box_size` escalar continuam válidas.
- Arquivos `.npz` antigos contendo apenas `box_size` escalar continuam sendo carregados.
- Para células não cúbicas, `box_size` retorna a matriz da caixa; código novo deve preferir `box_matrix` para evitar ambiguidades.
- A API pública da série 1.x continua disponível. Resultados numéricos em caixas triclínicas passam a usar a imagem mínima correta, que pode diferir da aproximação por arredondamento fracionário.


## [1.0.0] - 2026-12-13

### Added
- Primeira versão estável da API pública, com exports explícitos em `mdkit.__all__` e imports consistentes nos subpacotes.
- Referência da API, guia de validação científica, política de compatibilidade e guia de contribuição.
- Testes de contrato para os exports públicos, normalização de tipos atômicos e validações de topologia.
- Benchmarks com aquecimento configurável, amostras brutas, medianas, razão de desempenho LJ e diagnóstico de variação energética da malha PME.
- `pytest` configurado para importar diretamente o código em `src/`, mesmo sem instalação editável prévia.

### Changed
- Versão do pacote, `VERSION` e `mdkit.__version__` atualizados para `1.0.0`.
- Escritor de trajetórias cria imediatamente um sidecar marcado como incompleto; o sidecar é substituído atomicamente ao finalizar ou abortar a escrita.
- Metadados de trajetórias não podem mais sobrescrever campos estruturais de integridade (`complete`, dimensões, nomes dos arquivos e contadores).
- Erros durante a gravação do quadro inicial ou a amostragem inicial marcam a trajetória como incompleta.
- `AtomType` normaliza os parâmetros numéricos para `float`, permite `epsilon=0` para sítios sem contribuição LJ e rejeita massa/`sigma` não positivos; `ParticleSystem.topology` valida o tipo recebido.
- Documentação do README atualizada para refletir a versão estável e apontar para os novos guias.

### Compatibility
- Os nomes exportados em `mdkit.__all__` passam a representar a superfície pública suportada na série 1.x.
- Os módulos internos e atributos privados não fazem parte do compromisso de compatibilidade.
- Formatos `.npz` e `.npy` existentes continuam sendo utilizados; sidecars antigos sem o campo `complete` permanecem aceitos pelo leitor.

## [0.9.5] - 2026-12-12

### Added
- Correções topológicas 1-2/1-3 e escalações 1-4 em Ewald e PME, incluídas em energia, forças e virial.
- Análise MSD/VACF diretamente sobre o mapeamento de memória retornado por `open_streaming_trajectory`.
- Benchmarks reproduzíveis para pares diretos/lista de vizinhos e para PME.
- Validação de dimensões, valores finitos, tempos e integridade dos membros de trajetórias em fluxo.
- Marcação explícita de trajetórias interrompidas e rejeição de arquivos incompletos pelo leitor.
- Teste de integração confirma que exceções durante a dinâmica deixam a trajetória marcada como incompleta.

### Changed
- Versão do pacote e metadados atualizados para `0.9.5`.
- Sidecar de trajetória agora registra versão do MDkit, dimensões, intervalo de salvamento e tamanho da caixa.
- Documentação ampliada sobre as convenções e limitações das correções topológicas Ewald/PME.
- CI ampliada para validar também Python 3.13.

### Compatibility
- Os novos argumentos de Ewald/PME são opcionais. Por padrão, pares 1-2 e 1-3 de uma topologia são excluídos; use `exclude_bonded=False` para reproduzir a interação sem exceções topológicas.
- O formato `.npy` permanece compatível; sidecars antigos sem campo `complete` continuam legíveis.

## [0.9.0]
- PME por FFT, Green-Kubo para viscosidade/condutividade térmica, trajetórias em fluxo e suporte inicial a escalas 1-4.

## [0.8.0]
- Ewald direto, termos angulares/torsionais, NPT isotrópico, Nosé-Hoover e tipos atômicos.
