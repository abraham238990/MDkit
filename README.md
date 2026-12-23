# MDkit : Classical Molecular Dynamics in Python

**Autor:** Abraham Contreras

> **Biblioteca modular em Python para construção, execução e análise de simulações de Dinâmica Molecular clássica.**

---

## Visão Geral do Projeto

O **MDkit** é uma biblioteca em Python para montar, executar e analisar simulações de Dinâmica Molecular clássica (*Molecular Dynamics*, MD).

O código foi escrito para deixar os componentes de uma simulação fáceis de localizar e estudar. A definição das partículas, os potenciais, os integradores, as condições periódicas e as rotinas de análise ficam em módulos separados. Assim, é possível acompanhar o que acontece em cada etapa e testar mudanças sem precisar lidar com um motor muito grande.

O MDkit é um projeto de estudo e desenvolvimento de algoritmos. Ele não pretende substituir ferramentas como LAMMPS ou OpenMM, que oferecem desempenho e recursos para sistemas muito maiores. A ideia aqui é manter uma implementação menor, com código aberto e testes que ajudem a conferir os resultados.

- **Linguagem:** Python 3.9+
- **Biblioteca numérica:** NumPy.
- **Visualização:** Matplotlib.
- **Testes:** pytest.
- **Modelos de interação:** Lennard-Jones, Coulomb, Ewald, Morse par a par, Morse de ligação, ligações harmônicas, ângulos harmônicos e torsões próprias/impróprias, Urey–Bradley e Ryckaert–Bellemans.
- **Ensembles implementados:** NVE com restrições SHAKE/RATTLE, NVT, NPT isotrópico/anisotrópico por Monte Carlo e NPH isotrópico por Hamiltoniano estendido.
- **Dimensionalidade:** Sistemas bidimensionais (2D) e tridimensionais (3D).
- **Licença:** MIT.

![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green) ![Status](https://img.shields.io/badge/status-v1.5.0-blue)

---

## 1. Funcionalidades da versão 1.5.0

A v1.5.0 acrescenta restrições geométricas por SHAKE/RATTLE e dois termos usados em campos de força moleculares: Urey–Bradley e Ryckaert–Bellemans. As restrições são integradas por uma variante própria de Velocity Verlet. Nesta versão, o caminho com restrições é NVE; os termostatos, barostatos e o integrador NPH ainda não aplicam projeções compatíveis com suas equações estendidas.

A parte eletrostática introduzida na v1.3.0 continua disponível: Ewald direta, PME e PPPM podem ser comparadas pela energia e pelas forças ao variar a malha e os parâmetros da soma. A API das versões anteriores continua disponível.

| Funcionalidade | Descrição |
| --- | --- |
| Sistemas de partículas | Construção de sistemas em 2D e 3D. |
| Potencial de Lennard-Jones | Cálculo de energia potencial e forças, com deslocamento de energia ou deslocamento de força opcional no corte. |
| Condições periódicas de contorno | Caixas quadradas, cúbicas, ortorrômbicas e triclínicas. A imagem mínima é calculada a partir dos vetores da rede. |
| Potencial truncado e deslocado | Aplicação de raio de corte com deslocamento da energia. |
| Integração temporal | Euler-Cromer, Verlet de posição, Leapfrog, *Velocity Verlet*, `ConstrainedVelocityVerlet` com SHAKE/RATTLE, Langevin BAOAB e Nosé–Hoover de cadeia única. |
| Comparação de integradores | Execução controlada dos métodos a partir das mesmas condições iniciais, com métricas de energia, temperatura, momento linear e tempo de execução. |
| Ensemble NVE | Simulações com número de partículas, volume e energia constantes. |
| Termostato de Langevin | Controle térmico estocástico por meio do esquema de integração BAOAB. |
| Ensemble NVT | Simulações com número de partículas, volume e temperatura-alvo controlados estatisticamente por Langevin ou Nosé–Hoover. |
| Ensemble NPT | Barostato Monte Carlo isotrópico ou anisotrópico, com controle de pressão escalar ou tensorial. O modo flexível também propõe deformações de cisalhamento da célula. |
| Ensemble NPH | `NPHIntegrator` integra a dinâmica isotrópica de caixa com Hamiltoniano estendido; acompanha a entalpia estendida ao longo da trajetória. |
| Tensor de pressão | `pressure_tensor()` estima as componentes cinéticas e viriais por diferenças finitas de deformações afins. É uma análise opcional e mais cara que a pressão escalar. |
| Distribuição de Maxwell-Boltzmann | Funções de densidade de probabilidade para componentes de velocidade e módulo da velocidade em 2D e 3D. |
| Propriedades físicas | Energia cinética, potencial e total, temperatura, pressão escalar e tensor de pressão opcional, além de momento linear. |
| Análise estrutural | Cálculo da função de distribuição radial g(r). |
| Deslocamento quadrático médio | MSD médio sobre partículas e origens de tempo (via FFT), com reconstrução periódica ou uso de posições não embrulhadas salvas a cada passo de integração. |
| Autocorrelação de velocidades | VACF média sobre partículas e origens de tempo, com normalização opcional. |
| Coeficiente de difusão | Relação de Einstein (MSD) e relação de Green-Kubo (VACF), com janela configurável e erro padrão sobre partículas. |
| Transporte coletivo (Green–Kubo) | `viscosity_from_stress()` e `thermal_conductivity_from_heat_flux()` calculam integrais de autocorrelação de tensor de tensão e corrente de calor fornecidos pelo usuário. |
| Lista de vizinhos de Verlet | Lista reutilizável para Lennard-Jones, Coulomb, Morse e somas reais de Ewald/PME/PPPM. A construção percorre pares de células sem deduplicação global, usa blocos limitados e mantém suporte a caixas ortorrômbicas e triclínicas. |
| Gerenciador de listas | `NeighborListManager` mantém listas independentes por classe de interação, cutoff e skin, evitando que potenciais com cortes distintos carreguem sempre os mesmos pares candidatos. |
| Atualização adaptativa | A lista é reconstruída quando a soma dos dois maiores deslocamentos desde a última construção ultrapassa o `skin`. O critério pode ser configurado para voltar à regra conservadora anterior. |
| Avaliação direta em blocos | Lennard-Jones e Coulomb processam pares por blocos para limitar memória temporária sem alterar o custo assintótico $O(N^2)$. |
| Topologia de ligações | Classe `Topology`: pares ligados com $k$ e $r_0$ por ligação, construtores de cadeias e anéis, moléculas (componentes conexos) e exclusões por distância na topologia. |
| Potenciais ligados | `HarmonicBond`, `HarmonicAngle`, `PeriodicTorsion`, `HarmonicImproper`, `UreyBradley` e `RyckaertBellemans`, com parâmetros armazenados na `Topology`. |
| Restrições geométricas | `Topology.add_constraint()` define distâncias fixas; `add_rigid_molecule()` gera um conjunto independente de restrições para grupos rígidos não lineares; `ConstrainedVelocityVerlet` aplica SHAKE/RATTLE. |
| Morse ligado | `MorseBond` com profundidade e largura por ligação ou valores padrão do potencial. |
| Interações coulombianas | `Coulomb`: potencial $k_e q_iq_j/r$, cargas por partícula e deslocamento da energia e da força no corte. |
| Potencial de Morse | `Morse`: interação par a par anharmônica com profundidade, largura e distância de equilíbrio configuráveis. |
| Eletrostática periódica | `Ewald`, `PME` e `PPPM` usam a matriz da caixa para montar a rede recíproca; aceitam células 3D ortorrômbicas e triclínicas. |
| Tipos atômicos | `AtomType` e `ForceField` atribuem massa/carga e parâmetros LJ heterogêneos por partícula; mistura Lorentz–Berthelot ou geométrica. |
| Conversão de unidades | `UnitSystem` converte grandezas entre unidades internas e SI, com construtores para unidades reduzidas de Lennard-Jones e atômicas. |
| Cargas por partícula | `ParticleSystem(..., charges=...)`; sistemas antigos recebem cargas nulas por padrão. |
| Combinação de potenciais | `CompositePotential` e o operador `+`: `LennardJones() + HarmonicBond()` funciona com todos os integradores e ensembles. |
| Exclusão e escala de pares ligados | Lennard-Jones e Coulomb suportam exclusões topológicas e escala opcional de pares 1–4 (`one_four_scale`); o `ForceField` pode montar os dois potenciais não ligados. |
| Construção de sistemas ligados | `ParticleSystem.chains()` cria cadeias poliméricas em rede, sem sobreposição. |
| Análise molecular | Comprimentos de ligação, moléculas inteiras através das fronteiras periódicas, centro de massa, raio de giro e distância extremo a extremo. |
| Aviso de passo temporal | O `SimulationEngine` avisa quando $\omega_{max}\,\Delta t$ é grande demais para as ligações mais rígidas. |
| Correções de cauda do LJ | `tail_energy_per_particle()` e `tail_pressure()` em 2D e 3D, aplicadas apenas quando solicitadas. |
| Reprodutibilidade | Condições iniciais com sementes aleatórias controladas. |
| Exportação de dados | Armazenamento `.npz` convencional ou gravação incremental em `.npy` por `stream_trajectory_path`, com arrays mapeados em memória. |

As simulações utilizam unidades reduzidas, considerando:

$$
\varepsilon = \sigma = m = k_B = 1
$$

Essa abordagem simplifica as equações e permite estudar o comportamento físico do sistema sem depender inicialmente de unidades experimentais específicas.

---

## 2. Instalação e Configuração

O projeto utiliza uma estrutura de pacote Python e pode ser instalado diretamente a partir do repositório GitHub.

### Clonagem do Repositório

```bash
git clone https://github.com/abraham238990/MDkit.git
cd MDkit
```

### Instalação das Dependências

Recomenda-se utilizar um ambiente virtual para isolar as dependências do projeto:

```bash
python -m venv .venv
```

Ativação no Windows:

```bash
.venv\Scripts\activate
```

Ativação no Linux:

```bash
source .venv/bin/activate
```

Instalação do pacote e das dependências de desenvolvimento:

```bash
pip install -e ".[dev]"
```

Para instalar apenas o MDkit, use `pip install -e .`. A dependência de
visualização é opcional: `pip install -e ".[plot]"`. A API principal não
importa Matplotlib até que uma função de plotagem seja chamada.

### Documentação da versão 1.5.0

- [Referência da API pública](docs/API_REFERENCE.md) — classes, funções,
  parâmetros e contratos dos objetos retornados.
- [Validação científica e boas práticas](docs/SCIENTIFIC_VALIDATION.md) —
  testes numéricos, convergência e interpretação dos ensembles.
- [Política de estabilidade da API](docs/RELEASE_POLICY.md) — compatibilidade
  esperada durante a série 1.x.
- [Benchmarks](benchmarks/README.md) — execução, parâmetros e leitura dos
  resultados de desempenho.
- [Contribuição](CONTRIBUTING.md) — ambiente de desenvolvimento e testes.

---

## 3. Primeiro Exemplo: Simulação de Lennard-Jones

O exemplo abaixo demonstra como construir um sistema de partículas, configurar o potencial de interação e executar uma simulação utilizando o integrador *Velocity Verlet*. Ele permanece como método padrão do motor de simulação, mas pode ser substituído por qualquer um dos outros integradores disponíveis.

### Etapa 1: Importação dos Módulos

```python
from mdkit import (
    LennardJones,
    ParticleSystem,
    SimulationEngine,
    radial_distribution
)
```

### Etapa 2: Construção do Sistema

Inicialmente, criamos um sistema tridimensional de partículas organizadas em uma rede, com densidade e temperatura iniciais definidas:

```python
system = ParticleSystem.lattice(
    n_per_side=6,
    density=0.8,
    temperature=1.2,
    seed=67
)
```

O parâmetro `seed` garante que as condições iniciais possam ser reproduzidas em execuções posteriores.

### Etapa 3: Definição do Potencial e do Integrador

```python
engine = SimulationEngine(
    system,
    LennardJones(cutoff=2.5),
    dt=0.004
)
```

O potencial de Lennard-Jones utiliza um raio de corte de $2.5\sigma$, enquanto o passo de integração temporal é definido como $0.004$ unidades reduzidas.

### Etapa 4: Execução da Simulação

```python
# Etapa de equilibração
engine.run(2000)

# Etapa de produção e armazenamento dos resultados
result = engine.run(
    4000,
    sample_every=20,
    save_trajectory_every=40
)
```

### Etapa 5: Análise dos Resultados

```python
# Desvio relativo da energia no ensemble NVE
print(result.energy_drift())

# Função de distribuição radial
r, g = radial_distribution(
    result.trajectory,
    system.box_size
)
```

A função `energy_drift()` permite avaliar a conservação da energia total durante a simulação. Já a função de distribuição radial $g(r)$ fornece informações sobre a organização estrutural das partículas.

### Resultado da Simulação

![NVE run](docs/lj_nve.png)

*Exemplo de evolução da energia durante uma simulação no ensemble NVE.*

Para outros exemplos de utilização, consulte a pasta `examples/` do repositório.

---

## 4. Fundamentos Físicos e Algoritmos

### 4.1. Potencial de Lennard-Jones

O potencial de Lennard-Jones descreve a interação entre pares de partículas considerando contribuições atrativas e repulsivas.

Sua expressão matemática é:

$$
U(r)=4\varepsilon\left[
\left(\frac{\sigma}{r}\right)^{12}
-
\left(\frac{\sigma}{r}\right)^6
\right]
$$

Em que:

- $U(r)$: energia potencial de interação.
- $r$: distância entre as partículas.
- $\varepsilon$: profundidade do poço de potencial.
- $\sigma$: distância na qual o potencial é nulo.

A força entre duas partículas é obtida pelo gradiente negativo do potencial:

$$
F(r)=
\frac{24\varepsilon}{r}
\left[
2\left(\frac{\sigma}{r}\right)^{12}
-
\left(\frac{\sigma}{r}\right)^6
\right]
$$

Na implementação atual, o potencial é truncado e deslocado em relação à energia no raio de corte, garantindo continuidade da energia no limite de interação.

O raio de corte padrão é:

$$
r_c=2.5\sigma
$$

Não é aplicada correção de cauda (*tail correction*) nesta versão.

### 4.2. Integração Temporal

A versão 0.3.0 disponibiliza quatro integradores determinísticos e o integrador estocástico Langevin BAOAB. Todos implementam a mesma interface e podem ser utilizados pelo `SimulationEngine`, sem alterações no potencial de interação ou no restante do motor.

#### Euler-Cromer

O método Euler-Cromer, também conhecido como Euler semi-implícito, atualiza primeiro as velocidades e utiliza os novos valores para atualizar as posições:

$$
\mathbf{v}_{n+1}=\mathbf{v}_n+\mathbf{a}_n\Delta t
$$

$$
\mathbf{r}_{n+1}=\mathbf{r}_n+\mathbf{v}_{n+1}\Delta t
$$

É um método de primeira ordem, simples e computacionalmente econômico. Sua estrutura semi-implícita costuma ser mais adequada a problemas mecânicos do que a atualização explícita de Euler, mas sua precisão temporal é inferior à dos métodos de segunda ordem.

#### Verlet de posição

O Verlet clássico atualiza as posições a partir de duas configurações consecutivas:

$$
\mathbf{r}_{n+1}=2\mathbf{r}_n-\mathbf{r}_{n-1}
+\mathbf{a}_n\Delta t^2
$$

Como as velocidades não aparecem explicitamente nessa expressão, o MDkit as reconstrói para que propriedades como energia cinética e temperatura possam ser calculadas nos instantes inteiros:

$$
\mathbf{v}_{n+1}\approx
\frac{\mathbf{r}_{n+1}-\mathbf{r}_n}{\Delta t}
+\frac{\Delta t}{6}(2\mathbf{a}_{n+1}+\mathbf{a}_n)
$$

O integrador mantém internamente as posições não embrulhadas (*unwrapped*). Isso evita que a passagem de uma partícula pela fronteira periódica seja interpretada como um deslocamento artificialmente grande.

#### Leapfrog

No método Leapfrog, as velocidades são armazenadas em instantes intermediários, defasadas em meio passo em relação às posições:

$$
\mathbf{v}_{n+1/2}=\mathbf{v}_{n-1/2}+\mathbf{a}_n\Delta t
$$

$$
\mathbf{r}_{n+1}=\mathbf{r}_n+\mathbf{v}_{n+1/2}\Delta t
$$

Essa organização permite atualizar posições e velocidades alternadamente. Para manter compatibilidade com as propriedades termodinâmicas do motor, o MDkit também calcula e disponibiliza as velocidades sincronizadas nos instantes inteiros.

#### Velocity Verlet

O *Velocity Verlet* atualiza primeiro as posições e as velocidades intermediárias, recalcula as forças e conclui a atualização das velocidades:

$$
\mathbf{r}_{n+1}=\mathbf{r}_n+\mathbf{v}_n\Delta t
+\frac{1}{2}\mathbf{a}_n\Delta t^2
$$

$$
\mathbf{v}_{n+1}=\mathbf{v}_n+
\frac{1}{2}(\mathbf{a}_n+\mathbf{a}_{n+1})\Delta t
$$

É um método reversível no tempo, simplético e de segunda ordem, amplamente utilizado em simulações de Dinâmica Molecular. Por isso, continua sendo o integrador padrão do `SimulationEngine`.

#### Seleção do integrador

O integrador pode ser definido diretamente na criação do motor:

```python
from mdkit import (
    EulerCromer,
    Leapfrog,
    LennardJones,
    ParticleSystem,
    SimulationEngine,
    VelocityVerlet,
    Verlet,
)

system = ParticleSystem.lattice(
    n_per_side=6,
    density=0.8,
    temperature=1.2,
    seed=42,
)

engine = SimulationEngine(
    system,
    LennardJones(cutoff=2.5),
    integrator=Leapfrog(),  # EulerCromer(), Verlet() ou VelocityVerlet()
    dt=0.004,
)
result = engine.run(4000, sample_every=20)
```

Os integradores Leapfrog e Verlet possuem estado interno. Ao serem reutilizados em uma trajetória independente, devem ser reinicializados com `reset()`; a biblioteca também reinicializa automaticamente o histórico ao detectar um novo sistema, potencial ou passo temporal.

### 4.3. Propriedades Termodinâmicas

O MDkit calcula propriedades físicas fundamentais para acompanhar a evolução do sistema.

**Temperatura:**

$$
T=\frac{2K}{N_f k_B}
$$

Em que $K$ representa a energia cinética total e $N_f$ o número de graus de liberdade.

Para as simulações NVE existentes, o MDkit mantém a convenção de remover os graus de liberdade associados ao momento linear total:

$$
N_f=dN-d
$$

No integrador de Langevin, o ruído atua independentemente em todas as componentes de velocidade e o momento do centro de massa não é restringido. Por isso, a temperatura reportada no ensemble NVT utiliza:

$$
N_f=dN
$$

O motor seleciona a contagem de graus de liberdade de acordo com o integrador utilizado.

**Pressão:**

$$
P=\frac{2K+W}{dV}
$$

Em que o termo virial é definido por:

$$
W=\sum_{i<j}\mathbf{r}_{ij}\cdot\mathbf{F}_{ij}
$$

Sendo $d$ a dimensionalidade do sistema, $V$ o volume e $\mathbf{F}_{ij}$ a força entre as partículas.

---

### 4.4. Comparação entre Integradores

A função `compare_integrators()` executa os métodos a partir de cópias do mesmo sistema inicial. Assim, cada método recebe as mesmas posições, velocidades, massas, potencial, passo temporal e número de passos. O sistema original não é modificado.

```python
from mdkit import LennardJones, ParticleSystem, compare_integrators

system = ParticleSystem.lattice(
    n_per_side=5,
    density=0.8,
    temperature=1.0,
    seed=7,
)

comparison = compare_integrators(
    system=system,
    potential=LennardJones(cutoff=2.5),
    dt=0.002,
    steps=5000,
    sample_every=10,
)

for row in comparison.summary:
    print(
        f"{row['integrator']:>15} | "
        f"drift = {row['energy_drift']:.3e} | "
        f"runtime = {row['runtime_seconds']:.3f} s"
    )
```

A propriedade `comparison.summary` reúne os seguintes indicadores:

| Métrica | Interpretação |
| --- | --- |
| `energy_drift` | Maior desvio relativo da energia total em relação ao valor inicial. |
| `relative_energy_fluctuation` | Desvio-padrão da energia total normalizado pela energia média em módulo. |
| `mean_temperature` | Temperatura média durante a execução. |
| `temperature_std` | Desvio-padrão da temperatura. |
| `max_momentum_norm` | Maior módulo do momento linear total amostrado. |
| `runtime_seconds` | Tempo de parede medido para a execução. |

Os resultados completos ficam disponíveis em `comparison.results`, indexados pelo nome de cada integrador. Para obter uma simulação específica, use `comparison.by_name("VelocityVerlet")`. É possível fornecer uma lista personalizada de integradores ou um dicionário com rótulos próprios. As trajetórias só são armazenadas quando `save_trajectories=True`, pois isso aumenta o consumo de memória.

A comparação também pode ser visualizada com as funções de `mdkit.visualization.plots`:

```python
import matplotlib.pyplot as plt
from mdkit.visualization.plots import (
    plot_integrator_comparison,
    plot_integrator_energy_error,
)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_integrator_energy_error(comparison, ax=axes[0])
plot_integrator_comparison(comparison, metric="energy_drift", ax=axes[1])
fig.tight_layout()
plt.show()
```

Os tempos de execução servem como referência exploratória, não como benchmark rigoroso: podem variar com o processador, o sistema operacional, a carga da máquina e o ambiente Python. Uma comparação de precisão também depende do sistema físico e do passo temporal escolhido.

**Exemplo de saída do comparador** (sistema e parâmetros definidos em `examples/04_integrator_comparison.py`):

![Comparação entre integradores](docs/integrator_comparison.png)

---

### 4.5. Dinâmica de Langevin e Ensemble NVT

A versão 0.3.0 introduz o termostato de Langevin para permitir simulações no ensemble canônico (NVT). Nesse ensemble, o número de partículas e o volume permanecem constantes, enquanto a energia pode flutuar devido à troca de energia com um reservatório térmico.

A equação de movimento de uma partícula é escrita como:

$$
m_i\frac{d\mathbf{v}_i}{dt}=\mathbf{F}_i-m_i\gamma\mathbf{v}_i+\mathbf{R}_i(t)
$$

Em que $m_i$ é a massa da partícula, $\mathbf{F}_i$ é a força conservativa, $\gamma$ é o coeficiente de atrito e $\mathbf{R}_i(t)$ é uma força aleatória com média nula. A amplitude do ruído está relacionada à temperatura pelo teorema de flutuação-dissipação:

$$
\langle R_{i,\alpha}(t)R_{j,\beta}(t')\rangle=
2m_i\gamma k_BT\,\delta_{ij}\delta_{\alpha\beta}\delta(t-t')
$$

No MDkit, as unidades reduzidas adotam $k_B=1$. A versão 0.3.0 implementa a divisão simétrica BAOAB (B-A-O-A-B), que combina atualizações de força, deslocamento e uma etapa exata de Ornstein-Uhlenbeck para o termostato.

#### Configuração de uma simulação NVT

```python
from mdkit import LangevinBAOAB, LennardJones, ParticleSystem, SimulationEngine

system = ParticleSystem.lattice(
    n_per_side=5,
    density=0.7,
    temperature=1.5,
    seed=17,
)

thermostat = LangevinBAOAB(
    temperature=1.0,  # temperatura-alvo T*
    gamma=1.0,        # coeficiente de atrito γ*
    seed=2026,        # reprodutibilidade do ruído
)

engine = SimulationEngine(
    system,
    LennardJones(cutoff=2.5),
    integrator=thermostat,
    dt=0.002,
)

# Equilibração
engine.run(steps=5000, sample_every=20)

# Produção
result = engine.run(
    steps=15000,
    sample_every=20,
    save_trajectory_every=100,
)

print(result.metadata["ensemble"])          # NVT
print(result.metadata["target_temperature"]) # 1.0
print(result.temperature.mean())
```

O parâmetro `temperature` define a temperatura-alvo, `gamma` controla a intensidade do acoplamento dissipativo ao banho térmico e `seed` controla a sequência pseudoaleatória utilizada pelo termostato. Com a mesma condição inicial, os mesmos parâmetros e a mesma semente, a trajetória é reprodutível.

A classe `Langevin` também está disponível como um alias de `LangevinBAOAB`. A classe `VelocityVerlet` continua sendo o integrador padrão, de modo que simulações NVE já existentes permanecem compatíveis.

#### Distribuição de velocidades

No equilíbrio térmico, cada componente cartesiana da velocidade segue uma distribuição gaussiana:

$$
f(v_\alpha)=\sqrt{\frac{m}{2\pi k_BT}}\exp\left(-\frac{mv_\alpha^2}{2k_BT}\right)
$$

O MDkit disponibiliza as funções `maxwell_boltzmann_velocity_pdf()` e `maxwell_boltzmann_speed_pdf()` para calcular, respectivamente, a densidade de probabilidade de uma componente de velocidade e a distribuição do módulo da velocidade em 2D ou 3D. Para comparar os dados de uma simulação com a distribuição teórica, também é possível utilizar:

```python
from mdkit.visualization.plots import plot_velocity_component_distribution

plot_velocity_component_distribution(
    system,
    temperature=1.0,
    component=0,
    bins=35,
)
```

A concordância deve ser avaliada após a equilibração e com uma quantidade suficiente de partículas e amostras. A temperatura instantânea apresenta flutuações naturais no ensemble NVT; portanto, não se espera que permaneça exatamente igual ao valor-alvo em todos os instantes.

**Observação:** a energia total não é conservada em uma simulação Langevin, pois o sistema troca energia com o reservatório térmico. Assim, `energy_drift()` continua disponível, mas não deve ser utilizado como critério de conservação para validar uma trajetória NVT. Nesse caso, devem ser avaliados a temperatura média, suas flutuações, a distribuição de velocidades e a reprodutibilidade estatística.

### 4.6. Transporte: MSD, VACF e Coeficiente de Difusão

A versão 0.4.0 calcula o coeficiente de **autodifusão** $D$ por duas rotas independentes, que devem concordar para um sistema em equilíbrio.

**Relação de Einstein**, a partir do deslocamento quadrático médio:

$$
\mathrm{MSD}(\tau)=\left\langle \left|\mathbf{r}_i(t+\tau)-\mathbf{r}_i(t)\right|^2\right\rangle_{i,t},
\qquad
D=\lim_{\tau\to\infty}\frac{\mathrm{MSD}(\tau)}{2d\,\tau}
$$

**Relação de Green-Kubo**, a partir da autocorrelação de velocidades:

$$
C(\tau)=\left\langle \mathbf{v}_i(t)\cdot\mathbf{v}_i(t+\tau)\right\rangle_{i,t},
\qquad
D=\frac{1}{d}\int_0^\infty C(\tau)\,d\tau
$$

Em ambos os casos, $d$ é a dimensionalidade do sistema e a média é feita sobre todas as partículas e sobre **todas** as origens de tempo (janela deslizante), calculada com FFT, com custo $O(T\log T)$ no número de quadros $T$.

#### Protocolo recomendado

1. **Equilibrar** com Langevin (NVT) na temperatura desejada.
2. **Produzir em NVE** (Velocity Verlet), para que a dinâmica seja newtoniana. O atrito do termostato altera os coeficientes de transporte; por isso `diffusion_coefficient()` emite um aviso quando recebe uma trajetória NVT.
3. **Salvar posições e velocidades** com `save_trajectory_every` e `save_velocities=True`. O espaçamento entre quadros deve ser pequeno o suficiente para que nenhuma partícula se desloque mais que cerca de $L/4$ entre dois quadros e para resolver o decaimento da VACF (para o líquido LJ, $\leq 0{,}04$).
4. **Escolher a janela** de ajuste (regime linear do MSD, platô da integral de Green-Kubo) inspecionando os gráficos.

```python
from mdkit import (
    LangevinBAOAB, LennardJones, ParticleSystem, SimulationEngine, VelocityVerlet,
    diffusion_coefficient, mean_squared_displacement, velocity_autocorrelation,
)

system = ParticleSystem.lattice(6, density=0.8, temperature=1.5, seed=42)
potential = LennardJones(cutoff=2.5, neighbor_skin=0.3)

# 1) equilibração NVT
SimulationEngine(system, potential, LangevinBAOAB(1.0, gamma=1.0, seed=42), dt=0.004).run(6000)

# 2) produção NVE, salvando posições e velocidades
engine = SimulationEngine(system, potential, VelocityVerlet(), dt=0.004)
engine.run(2000)
result = engine.run(50_000, sample_every=100, save_trajectory_every=10, save_velocities=True)

# 3) análise
estimates = diffusion_coefficient(result, "both", window=(4.0, 12.0), max_lag=500)
print(estimates["msd"])         # D* = 0.06255 ± 0.00095  (einstein-msd, ...)
print(estimates["green_kubo"])  # D* = 0.06221 ± 0.00089  (green-kubo, ...)

t, msd = mean_squared_displacement(result, max_lag=500)
t, vacf = velocity_autocorrelation(result, max_lag=500, normalize=True)
```

![Difusão do líquido de Lennard-Jones](docs/diffusion_lj.png)

*Líquido de Lennard-Jones ($N=216$, $\rho^*=0{,}8$, $\langle T^*\rangle=0{,}981$, $r_c=2{,}5\sigma$, 50 000 passos de produção NVE, $t^*=200$). À esquerda, o MSD com a janela de ajuste; no centro, a VACF normalizada, com o lobo negativo causado pelo efeito de gaiola; à direita, a integral de Green-Kubo, cujo platô coincide com o valor do MSD.*

Resultado desse exemplo (`examples/06_diffusion.py`):

| Método | $D^*$ |
| --- | --- |
| Einstein (MSD) | $0{,}0626 \pm 0{,}0010$ |
| Green-Kubo (VACF) | $0{,}0622 \pm 0{,}0009$ |

As incertezas são o erro padrão da média sobre as partículas, tratadas como réplicas independentes. Esse critério ignora correlações coletivas e tende a ser otimista; ele não substitui uma análise com várias trajetórias independentes.

#### Validação analítica

Para partículas livres com atrito de Langevin ($m=1$), as três grandezas têm solução exata:

$$
D=\frac{k_BT}{\gamma},\qquad
\frac{C(t)}{C(0)}=e^{-\gamma t},\qquad
\mathrm{MSD}(t)=2dD\left[t-\frac{1-e^{-\gamma t}}{\gamma}\right]
$$

O exemplo `examples/07_free_brownian_validation.py` usa `IdealGas` com Langevin BAOAB ($T^*=1$, $\gamma=1$) e recupera esses resultados:

| Grandeza | Exato | MDkit |
| --- | --- | --- |
| $D^*$ (Einstein) | 1,000 | $0{,}976 \pm 0{,}018$ |
| $D^*$ (Green-Kubo) | 1,000 | $0{,}971 \pm 0{,}017$ |

![Validação com movimento browniano livre](docs/free_brownian_validation.png)

Dois testes adicionais são exatos, sem tolerância estatística: partículas livres em NVE têm $\mathrm{MSD}(t)=\langle v^2\rangle t^2$ e VACF constante, mesmo depois de atravessar a caixa periódica várias vezes, o que valida a reconstrução das posições não embrulhadas.

#### Cuidados na interpretação

- **Centro de massa.** Em Langevin, o ruído independente em cada partícula faz o centro de massa difundir. `remove_com=True` (padrão) subtrai esse deslocamento; em NVE com momento total nulo, a opção não tem efeito.
- **Efeito de tamanho finito.** $D$ depende do tamanho da caixa (em 3D, a correção de Yeh-Hummer cresce com $1/L$). Nenhuma correção é aplicada.
- **Janela.** O resultado depende da janela escolhida. `diffusion_from_msd()` avisa quando o MSD não é linear na janela (razão entre as inclinações das duas metades fora de $[0{,}8;\,1{,}25]$).
- **Memória.** Todos os quadros ficam em memória: $T\times N\times d\times 8$ bytes para posições e o mesmo para velocidades. Salvar também a trajetória não embrulhada requer memória adicional equivalente à trajetória de posições.

A reconstrução posterior a partir de quadros embrulhados pode falhar quando uma partícula atravessa mais de meia caixa entre dois quadros salvos. Para evitar essa ambiguidade, `SimulationEngine.run()` agora oferece `save_unwrapped_trajectory=True`. Nesse modo, o motor acumula os deslocamentos a cada passo de integração e salva as posições contínuas nos mesmos instantes da trajetória convencional:

```python
result = engine.run(
    steps=20_000,
    sample_every=100,
    save_trajectory_every=20,
    save_unwrapped_trajectory=True,
)
time, msd = mean_squared_displacement(result)  # usa automaticamente a trajetória contínua
```

O deslocamento real por passo precisa ser menor que o raio de imagem mínima da caixa; caso contrário, não é possível reconstruir de forma inequívoca o caminho entre duas posições embrulhadas. Em NPT, uma proposta de volume aceita aplica o mesmo escalonamento às coordenadas contínuas. A matriz da caixa é salva em `.npz`, e arquivos antigos continuam compatíveis.

### 4.7. Lista de Vizinhos de Verlet (opcional)

Os potenciais de Lennard-Jones, Coulomb e Morse aceitam `neighbor_skin`, que ativa uma lista de pares com distância menor que $r_c+\text{skin}$. Por padrão, a lista é reconstruída quando a soma dos deslocamentos das duas partículas que mais se moveram desde a construção anterior ultrapassa o `skin`. Essa condição permite aproveitar melhor a lista sem perder pares que possam entrar no corte físico. Com `adaptive=False`, `VerletNeighborList` usa o critério conservador anterior, baseado em duas vezes o maior deslocamento. Cada potencial continua aplicando seu próprio raio de corte e suas exclusões.

Uma lista pode ser criada automaticamente para um único potencial:

```python
potential = LennardJones(cutoff=2.5, neighbor_skin=0.3)
```

Uma mesma lista ainda pode ser compartilhada por potenciais com cortes diferentes, desde que o cutoff da lista cubra o maior deles:

```python
from mdkit import Coulomb, LennardJones, VerletNeighborList

shared = VerletNeighborList(cutoff=3.0, skin=0.3)
potential = LennardJones(cutoff=2.5, neighbor_list=shared) + Coulomb(
    cutoff=3.0, neighbor_list=shared
)
```

Quando os cortes são diferentes e a lista maior armazena muitos pares que uma interação nunca usa, `NeighborListManager` permite manter uma lista para cada classe:

```python
from mdkit import (
    Coulomb,
    LennardJones,
    NeighborListManager,
)

manager = NeighborListManager(skin=0.3, max_pairs_per_chunk=65536)
lj_pairs = manager.for_interaction("lennard-jones", cutoff=2.5)
coulomb_pairs = manager.for_interaction("coulomb", cutoff=3.0)

potential = LennardJones(cutoff=2.5, neighbor_list=lj_pairs) + Coulomb(
    cutoff=3.0, neighbor_list=coulomb_pairs
)
```

Chamadas repetidas a `for_interaction()` com o mesmo nome, cutoff e skin devolvem a mesma lista. Classes ou cortes diferentes recebem listas independentes. `manager.statistics()` retorna os contadores de cada uma.

Durante a construção, os pares de células são visitados uma única vez. Os candidatos entre células diferentes são enumerados em blocos, e pares dentro de uma célula densa são percorridos por linhas triangulares também limitadas por `max_pairs_per_chunk`. Assim, a memória temporária não precisa crescer com o produto completo das ocupações de duas células. A lista final ainda precisa armazenar todos os pares dentro de `cutoff + skin`.

Em distribuições homogêneas, o custo de construção se aproxima de $O(N+K)$, onde $K$ é o número de pares candidatos encontrados. Em um agrupamento muito denso, muitos pares podem estar dentro do corte e $K$ pode chegar a $O(N^2)$. As listas reduzem trabalho quando a distribuição espacial permite; elas não eliminam o custo físico de interações locais numerosas.

A lista precisa de um corte finito e deve respeitar $r_{c,\max}+\text{skin}\leq r_{\mathrm{img}}$, em que $r_{\mathrm{img}}$ é metade do comprimento do menor vetor de rede não nulo. Em uma caixa cúbica, esse limite é $L/2$. A lista guarda candidatos; cada potencial ainda aplica seu próprio corte e suas exclusões topológicas.

O caminho de avaliação completa dos potenciais continua disponível e permanece $O(N^2)$. Para obter o benefício das células, configure `neighbor_skin` ou compartilhe uma instância de `VerletNeighborList`. As exclusões do Lennard-Jones também são filtradas por chaves de pares, sem criar uma segunda matriz booleana $N\times N$ durante a avaliação com lista.

#### Deslocamento de força no Lennard-Jones

Por padrão, `LennardJones` preserva o deslocamento apenas da energia (`shift=True`), que torna $U(r_c)=0$, mas deixa uma descontinuidade na força. A opção `force_shift=True` também corrige a inclinação no corte:

$$
U_{fs}(r)=U(r)-U(r_c)+(r-r_c)F(r_c),\qquad F_{fs}(r)=F(r)-F(r_c)
$$

Assim, energia e força tendem continuamente a zero quando $r\to r_c$. A opção requer corte finito e tem precedência sobre `shift`; o padrão anterior não muda. As funções de correção de cauda ainda não são válidas para esse potencial modificado e geram `ValueError` quando chamadas com `force_shift=True`.


### 4.8. Partículas Ligadas e Potencial Harmônico

A partir da versão 0.5.0, o MDkit separa dois conceitos: a **topologia** diz *quais* partículas estão conectadas e armazena os parâmetros associados; o **potencial** diz *como* elas interagem. Na versão 0.8.0, essa estrutura foi ampliada para armazenar ligações, ângulos, diedros próprios e diedros impróprios; na 0.9.0, também permite identificar pares por distância topológica para exclusões e escalas 1–4, sem exigir alterações nos integradores.

O potencial harmônico entre duas partículas ligadas, a força e a contribuição ao virial são:

$$
U(r)=\frac12 k\,(r-r_0)^2,\qquad
\vec F_i=-k\,(r-r_0)\,\hat r_{ij},\qquad
W=\sum_{\text{ligações}}\vec r_{ij}\cdot\vec F_{ij}=-\sum_{\text{ligações}} k\,(r-r_0)\,r
$$

#### Definindo as ligações

```python
from mdkit import Topology

topology = Topology()
topology.add_bond(0, 1, k=100.0, r0=1.0)      # parâmetros próprios desta ligação
topology.add_bond(1, 2)                       # k e r0 ficam para o potencial (padrão)
topology.add_bonds([(2, 3), (3, 4)], k=50.0)  # várias ligações com o mesmo k

chains = Topology.chain(12, n_chains=18, k=100.0, r0=1.0)  # 18 cadeias de 12 contas
ring = Topology.ring(6, k=100.0, r0=1.0)                   # anel de 6 contas

system.topology = chains   # validada: os índices precisam existir no sistema
```

Cada ligação guarda `k` e `r0`; se algum for `None`, vale o padrão informado em `HarmonicBond(k=..., r0=...)`. Valores próprios da ligação sempre têm precedência. Ligações duplicadas, de uma partícula consigo mesma ou com parâmetros negativos são rejeitadas.

Para um polímero em rede sem sobreposição, `ParticleSystem.chains()` percorre os sítios da rede em serpentina (contas consecutivas são vizinhas) e divide o caminho em cadeias:

```python
system = ParticleSystem.chains(
    n_per_side=6, chain_length=12, density=0.6, temperature=1.0, k=100.0, r0=1.0, seed=7
)
```

#### Combinando potenciais

Energia, forças e virial são aditivos; por isso a soma de potenciais se comporta como qualquer outro potencial:

```python
from mdkit import HarmonicBond, LennardJones, LangevinBAOAB, SimulationEngine

potential = LennardJones(cutoff=2.5, neighbor_skin=0.3) + HarmonicBond()
engine = SimulationEngine(system, potential, LangevinBAOAB(1.0, gamma=1.0, seed=7), dt=0.003)
result = engine.run(40_000, sample_every=200, save_trajectory_every=200)

potential.energy_breakdown(system)   # {'LennardJones': ..., 'HarmonicBond': ...}
```

Os metadados do resultado registram o número de ligações e os parâmetros de cada componente (`n_bonds`, `potential_parameters`).

#### Lennard-Jones entre partículas ligadas

Por convenção, a ligação substitui a interação não ligada entre os pares ligados. Por isso `LennardJones` omite, por padrão, os pares conectados na topologia (`exclude_bonded=True`). `exclusion_depth=2` omite também os pares 1-3 (separados por duas ligações), e assim por diante; `exclude_bonded=False` mantém a interação de Lennard-Jones entre todos os pares. Sistemas sem ligações **não são afetados**, e a lista de vizinhos respeita as exclusões.

#### Passo temporal

As ligações são as vibrações mais rápidas do sistema. Para um par com massas $m_1$ e $m_2$, $\omega=\sqrt{k/\mu}$ com $\mu=m_1m_2/(m_1+m_2)$ e, em uma cadeia longa de massas iguais, $\omega_{max}=\sqrt{4k/m}$. O Velocity Verlet é instável para $\omega\,\Delta t>2$ e impreciso muito antes disso. `HarmonicBond.max_frequency()` calcula uma cota superior de $\omega_{max}$, e o `SimulationEngine` emite um aviso quando $\omega_{max}\Delta t>0{,}5$, sugerindo $\Delta t\leq 0{,}1/\omega_{max}$. Como referência, $k=100$ ($\omega_{max}=20$) com $\Delta t=0{,}003$ dá $\omega_{max}\Delta t=0{,}06$.

#### Análise de moléculas

```python
from mdkit import bond_lengths, radius_of_gyration, end_to_end_distance, unwrap_molecules

bond_lengths(result.trajectory, system.topology, system.box_size)       # (quadros, ligações)
radius_of_gyration(result.trajectory, system.topology, system.box_size) # (quadros, moléculas)
end_to_end_distance(result.trajectory, system.topology, system.box_size)
```

Essas funções tornam as moléculas inteiras seguindo as ligações através das fronteiras periódicas (`unwrap_molecules`), de modo que o centro de massa e o raio de giro não são distorcidos quando uma cadeia atravessa a caixa. `end_to_end_distance` só é definida para cadeias lineares; anéis e moléculas ramificadas retornam `nan`.

#### Validação

**Dímero.** Duas partículas de massas 1 e 3 ligadas por uma mola ($k=10$, $r_0=1$) oscilam com $\omega=\sqrt{k/\mu}=3{,}6515$. A simulação NVE (`examples/08_harmonic_dimer.py`) reproduz $r(t)=r_0+A\cos(\omega t)$ com desvio máximo de $1{,}2\times10^{-5}$ e deriva relativa de energia de $1{,}3\times10^{-5}$.

![Vibração de um dímero](docs/harmonic_dimer.png)

**Estatística de Boltzmann.** Em cadeias ideais (apenas ligações harmônicas, sem interação não ligada) os comprimentos de ligação são independentes, com distribuição exata $P(r)\propto r^2\exp\left[-k(r-r_0)^2/2k_BT\right]$. Com Langevin ($k=50$, $T^*=1$), o comprimento médio e a variância $\langle(r-r_0)^2\rangle$ coincidem com a integração numérica dessa distribuição, a $0{,}03\,\%$ e $0{,}5\,\%$, respectivamente.

**Polímero esferas-e-molas.** O exemplo `examples/09_bead_spring_polymer.py` simula 18 cadeias de 12 contas ($\rho^*=0{,}6$, $k=100$, $r_0=1$, $T^*=1$, Langevin) com Lennard-Jones entre as contas não ligadas:

| Grandeza | Resultado |
| --- | --- |
| $\langle T^*\rangle$ | 1,004 |
| Comprimento médio da ligação | 0,998 ($r_0=1$) |
| $\langle R_g\rangle$ (rede inicial → final) | 2,11 → 1,63 |
| $\langle R_{ee}\rangle$ | 3,83 |
| $\langle R_{ee}^2\rangle/\langle R_g^2\rangle$ | 5,99 |

A razão $\langle R_{ee}^2\rangle/\langle R_g^2\rangle$ vale 6 para uma cadeia gaussiana ideal. O resultado é uma verificação qualitativa de uma única trajetória curta com cadeias pequenas, e não um estudo estatístico de escala.

![Polímero esferas-e-molas](docs/bead_spring_polymer.png)

### 4.9. Correções de Cauda do Lennard-Jones

O truncamento em $r_c$ ignora as interações de longo alcance. Supondo $g(r)=1$ para $r>r_c$, as contribuições são (em 3D):

$$
\frac{U_{cauda}}{N}=\frac{8}{3}\pi\rho\varepsilon\sigma^3\left[\frac13\left(\frac{\sigma}{r_c}\right)^{9}-\left(\frac{\sigma}{r_c}\right)^{3}\right],
\qquad
P_{cauda}=\frac{16}{3}\pi\rho^2\varepsilon\sigma^3\left[\frac23\left(\frac{\sigma}{r_c}\right)^{9}-\left(\frac{\sigma}{r_c}\right)^{3}\right]
$$

```python
lj = LennardJones(cutoff=2.5)
lj.tail_pressure(density=0.8, dim=3)               # somar à pressão medida
lj.tail_energy_per_particle(density=0.8, dim=3)    # somar à energia SEM deslocamento
```

As fórmulas em 2D também estão disponíveis (`dim=2`) e foram verificadas contra integrais numéricas. As correções **não são aplicadas automaticamente**: o comportamento das simulações existentes não muda. A correção de energia vale para o potencial truncado *sem* deslocamento; a energia deslocada difere dela por uma constante por par dentro do raio de corte. A correção da pressão independe do deslocamento.


### 4.10. Interações Coulombianas e Potencial de Morse

A versão 0.6.0 introduz dois modelos de interação par a par. O primeiro descreve a interação eletrostática entre partículas carregadas; o segundo amplia a biblioteca com um potencial anharmônico de curto alcance.

#### Potencial Coulombiano

A energia potencial entre duas partículas com cargas $q_i$ e $q_j$ é:

$$
U_{ij}(r)=k_e\frac{q_iq_j}{r}
$$

O módulo radial da força é:

$$
F_{ij}(r)=k_e\frac{q_iq_j}{r^2}
$$

O sinal do produto $q_iq_j$ determina o caráter da interação: cargas de mesmo sinal se repelem e cargas de sinais opostos se atraem. As cargas são armazenadas em `ParticleSystem.charges`; quando não são informadas, todas as partículas recebem carga zero.

```python
import numpy as np
from mdkit import Coulomb, ParticleSystem, SimulationEngine

positions = np.array([[4.0, 5.0, 5.0], [6.0, 5.0, 5.0]])
system = ParticleSystem(
    positions=positions,
    velocities=np.zeros_like(positions),
    masses=np.ones(2),
    box_size=12.0,
    charges=[1.0, -1.0],
)

potential = Coulomb(
    coulomb_constant=1.0,
    cutoff=4.0,
    shift="force",
    neighbor_skin=0.3,
)
engine = SimulationEngine(system, potential, dt=0.001)
result = engine.run(steps=1000, sample_every=10)
```

O parâmetro `shift` aceita três opções: `"none"`, que não modifica a expressão; `"energy"`, que subtrai o valor da energia no corte; e `"force"`, que também corrige a inclinação do potencial para que energia e força tendam continuamente a zero em $r_c$. Com um corte finito, o deslocamento de força é o padrão. Sem corte (`cutoff=None`), o deslocamento é desativado.

As interações Coulombianas omitem, por padrão, pares ligados diretamente pela topologia (`exclude_bonded=True`). Esse comportamento pode ser alterado com `exclude_bonded=False` ou ampliado com `exclusion_depth`, da mesma forma que no Lennard-Jones.

**Limitação física importante:** `Coulomb` calcula pares pela imagem mínima e pode usar um corte finito. Sozinho, ele não soma as interações de longo alcance de um sistema periódico. Para isso, use `Ewald`, `PME` ou `PPPM`. Os três métodos aceitam caixas 3D ortorrômbicas e triclínicas. Por padrão, exigem carga total nula; `neutralizing_background=True` ativa o fundo uniforme para sistemas com carga líquida. A correção de superfície é escolhida com `surface_dielectric`. O padrão `tin-foil` corresponde a uma fronteira condutora e não adiciona termo de superfície. Uma permissividade finita ativa a correção dipolar para uma fronteira macroscópica esférica e exige carga total nula. A forma $1/r$ também é usada em sistemas 2D; nesse caso, ela representa a interação Coulombiana tridimensional restrita a um plano, e não o potencial logarítmico de um campo estritamente bidimensional. A constante `coulomb_constant` e as cargas precisam ser expressas em um sistema de unidades consistente; o valor padrão 1 é uma convenção reduzida, não uma conversão automática para unidades SI.

#### Potencial de Morse

O potencial de Morse é uma alternativa anharmônica ao potencial harmônico:

$$
U(r)=D_e\left[1-e^{-a(r-r_e)}\right]^2-D_e
$$

Em que $D_e$ é a profundidade do poço, $a$ controla sua largura e $r_e$ é a distância de equilíbrio. Ao contrário do potencial harmônico, a energia de Morse se aproxima de zero quando a distância aumenta, permitindo representar qualitativamente o enfraquecimento e a dissociação de uma interação.

```python
from mdkit import Morse

morse = Morse(
    depth=1.0,
    alpha=2.0,
    r_e=1.0,
    cutoff=3.0,
    shift=True,
    neighbor_skin=0.3,
)
```

Nesta versão, `Morse` é um potencial par a par aplicado aos pares elegíveis do sistema. Por padrão, ele não exclui pares ligados; use `exclude_bonded=True` caso queira aplicar essa exclusão. O parâmetro `shift=True` desloca a energia no corte, mas não modifica a força. Morse ainda não é um potencial de ligação associado individualmente aos parâmetros armazenados em `Topology`; para esse uso, o potencial harmônico `HarmonicBond` permanece disponível.

#### Combinação de interações

Os novos potenciais podem ser somados aos modelos já existentes. Uma configuração possível combina ligações harmônicas, repulsão de Lennard-Jones e eletrostática:

```python
from mdkit import Coulomb, HarmonicBond, LennardJones, VerletNeighborList

shared = VerletNeighborList(cutoff=3.0, skin=0.3)
potential = (
    HarmonicBond()
    + LennardJones(cutoff=2.5, neighbor_list=shared)
    + Coulomb(cutoff=3.0, neighbor_list=shared)
)
```

A topologia define a conectividade e os termos ligados; os potenciais definem as respectivas formas funcionais. A lista de vizinhos compartilhada contém candidatos não ligados, enquanto cada potencial aplica individualmente seu corte e suas exclusões.

### 4.11. Caixas ortorrômbicas e triclínicas

Até a v1.0.0, `ParticleSystem` recebia um único comprimento de caixa. Isso era suficiente para sistemas quadrados ou cúbicos, mas não descrevia uma célula com comprimentos diferentes em cada direção ou com vetores inclinados. Na v1.1.0, a caixa também pode ser informada como um vetor de comprimentos ortogonais ou como uma matriz de rede.

As colunas da matriz representam os vetores da caixa. As coordenadas cartesianas e fracionárias se relacionam por

$$
\mathbf{r}=\mathbf{H}\mathbf{s},
$$

em que $\mathbf{H}$ é a matriz da caixa e $\mathbf{s}$ contém as coordenadas fracionárias. Para arrays de partículas, o MDkit usa vetores linha e aplica a transformação equivalente `fractional @ box_matrix.T`.

Uma caixa ortorrômbica pode ser construída com os comprimentos de cada eixo:

```python
import numpy as np
from mdkit import ParticleSystem

positions = np.array([[1.0, 1.0, 1.0], [4.0, 3.0, 2.0]])
velocities = np.zeros_like(positions)
masses = np.ones(2)

system = ParticleSystem(
    positions,
    velocities,
    masses,
    box_size=np.array([12.0, 10.0, 8.0]),
)
```

Para uma célula triclínica, informe os vetores de rede como colunas da matriz:

```python
box = np.array([
    [12.0, 2.8, 1.2],
    [ 0.0, 11.0, 1.6],
    [ 0.0,  0.0, 10.0],
])

system = ParticleSystem(positions, velocities, masses, box=box)
```

O argumento escalar antigo continua funcionando. Para inspecionar a geometria em qualquer caso, use `system.box_matrix`; `system.box_lengths` retorna os comprimentos dos vetores de rede, `system.cell_heights` retorna as distâncias entre faces opostas e `system.volume` calcula $|\det(\mathbf{H})|$.

A imagem mínima procura o vetor de rede que produz a menor distância cartesiana. Isso importa em caixas inclinadas: arredondar cada coordenada fracionária separadamente pode escolher uma imagem que não é a mais próxima. A lista de vizinhos usa células nas coordenadas fracionárias e considera as alturas da caixa para não perder pares próximos.

O corte de uma interação periódica deve respeitar

$$
r_c + \text{skin} \leq r_{\mathrm{img}}, \qquad
r_{\mathrm{img}}=\frac{1}{2}\min_{\mathbf{n}\in\mathbb{Z}^d,\,\mathbf{n}\neq0}
|\mathbf{H}\mathbf{n}|.
$$

Para caixas cúbicas, $r_{\mathrm{img}}=L/2$. Em células inclinadas, o limite depende da rede completa, e não apenas do menor comprimento de aresta. A mesma convenção é usada por `LennardJones`, `Coulomb`, `Morse`, `Ewald`, `PME` e pelos potenciais ligados.

A matriz da caixa também é mantida ao copiar e salvar um sistema. Arquivos `.npz` antigos, que armazenam apenas `box_size` escalar, continuam sendo aceitos.

---

## Recursos adicionados na v1.4.0

### Controle anisotrópico da pressão

`AnisotropicMonteCarloBarostat` permite usar uma pressão escalar ou uma matriz simétrica de tensão externa. No modo `diagonal`, as dimensões da caixa mudam separadamente. No modo `flexible`, a proposta também inclui deformações de cisalhamento. A matriz de deformação é obtida por uma exponencial simétrica e aplicada tanto às posições quanto aos vetores da caixa.

A probabilidade de aceitação inclui o jacobiano configuracional $N\,\mathrm{tr}(E)$. O trabalho externo é integrado ao longo do caminho de deformação; para uma tensão hidrostática, o resultado é exatamente $P\,\Delta V$. O modo flexível é uma amostragem Monte Carlo de deformações, não uma integração determinística de Parrinello–Rahman.

### Tensor de pressão

`pressure_tensor(system, potential)` retorna a contribuição cinética e a contribuição virial. O virial tensorial é calculado por diferenças finitas de energia sob pequenas deformações afins, mantendo as coordenadas fracionárias. É uma rotina genérica, mas custa duas avaliações de potencial por componente independente de deformação.

Também é possível pedir ao `SimulationEngine` que salve o tensor em cada amostra termodinâmica:

```python
result = SimulationEngine(
    system,
    potential,
    integrator,
    dt=0.002,
    sample_pressure_tensor=True,
).run(1000, sample_every=20)

print(result.pressure_tensor[-1])
print(result.box_matrices.shape)  # caixa registrada em cada amostra
```

As matrizes da caixa também são armazenadas em `SimulationResult.box_matrices` e em arquivos `.npz`, permitindo acompanhar mudanças de forma durante o NPT anisotrópico.

### Ensemble NPH

`NPHIntegrator` usa uma divisão simétrica do Hamiltoniano estendido isotrópico:

$$
H = K_{\mathrm{peculiar}} + U + P_{\mathrm{ext}}V + \frac{p_\eta^2}{2W}.
$$

A caixa muda de volume, mas sua forma é preservada. As velocidades em `ParticleSystem` são velocidades peculiares; a expansão afim é tratada pela coordenada logarítmica da caixa. A série `result.extended_energy` registra a entalpia estendida, e `result.energy_drift()` usa essa série ao avaliar uma simulação NPH.

No benchmark incluído, usei 27 partículas de Lennard-Jones a densidade 0,2, massa do pistão 1000 e duração física de 0,02. O desvio relativo máximo da entalpia estendida caiu de $2{,}89\times10^{-9}$ com $\Delta t=10^{-3}$ para $7{,}22\times10^{-10}$ com $\Delta t=5\times10^{-4}$, e continuou diminuindo com passos menores. Esse é um teste numérico curto, não uma garantia de conservação para outros sistemas. Os parâmetros e resultados brutos estão em `benchmarks/ensembles_v140.json`.

## Recursos de eletrostática adicionados na v1.3.0

### PPPM e comparação com Ewald

`PPPM` (`ParticleParticleParticleMesh`) é uma alternativa à PME. Os dois métodos distribuem as cargas em uma malha fracionária e usam FFTs para a parte recíproca. Nesta implementação, PPPM diferencia o potencial na malha no espaço de Fourier usando `i*k` e interpola o campo para as partículas. A PME calcula as forças derivando a energia em relação aos pesos de atribuição.

```python
from mdkit import Ewald, PME, PPPM

reference = Ewald(alpha=0.35, real_cutoff=4.2, kmax=9)
pme = PME(alpha=0.35, real_cutoff=4.2, mesh=(48, 48, 48))
pppm = PPPM(alpha=0.35, real_cutoff=4.2, mesh=(48, 48, 48))

# Compare energia, forças e virial para o mesmo sistema.
ref_result = reference.compute(system)
pme_result = pme.compute(system)
pppm_result = pppm.compute(system)
```

As três classes aceitam matrizes de caixa ortorrômbicas e triclínicas. Para uma célula não cúbica, a malha pode ser fornecida como uma tupla `(nx, ny, nz)`, permitindo escolher resoluções diferentes ao longo das direções da rede. A soma real continua sujeita ao raio de imagem única da caixa.

### Fundo neutralizante

Sistemas periódicos com carga total diferente de zero exigem uma escolha explícita. Com `neutralizing_background=True`, o MDkit adiciona um fundo uniforme de carga oposta. O termo de energia usado é

$$
U_{\mathrm{bg}}=-\frac{\pi k_e Q^2}{2\alpha^2 V},
$$

onde $Q$ é a carga líquida da célula e $V$ é seu volume. O fundo é uniforme e, portanto, não acrescenta força sobre as partículas. Ele altera a energia e o virial.

```python
from mdkit import PME

electrostatics = PME(
    alpha=0.35,
    real_cutoff=4.2,
    mesh=48,
    neutralizing_background=True,
)
```

O fundo neutralizante representa uma aproximação macroscópica. Ele não substitui contraíons explícitos e não deve ser ativado apenas para contornar uma carga total incorreta no modelo.

### Correção de superfície

O padrão `surface_dielectric="tin-foil"` corresponde a uma fronteira condutora e não adiciona termo de superfície. Para uma fronteira esférica com permissividade finita, passe `surface_dielectric="vacuum"` ou um valor numérico positivo. Nesse caso, o termo dipolar é

$$
U_{\mathrm{surf}}=\frac{2\pi k_e}{(2\epsilon_{\mathrm{out}}+1)V}|\mathbf{M}|^2,\qquad\mathbf{M}=\sum_i q_i\mathbf{r}_i.
$$

A correção de superfície exige carga total nula, pois o dipolo de uma célula carregada depende da origem escolhida. A expressão implementada representa uma fronteira macroscópica esférica; outras formas de amostra exigem outro tensor de despolarização.

```python
from mdkit import PME

pme_vacuum = PME(
    alpha=0.35,
    real_cutoff=4.2,
    mesh=48,
    surface_dielectric="vacuum",
)
```

### Como conferir a convergência

Use `Ewald` como referência e compare energia, forças e virial. Para PME e PPPM, aumente a malha gradualmente. Para Ewald, aumente `kmax` e confira o efeito de `alpha` e `real_cutoff`. Os parâmetros não devem ser ajustados isoladamente: a divisão entre as somas real e recíproca muda com `alpha`. Os exemplos e o benchmark `benchmarks/bench_electrostatics_convergence.py` registram essas comparações para caixas ortorrômbicas e triclínicas.

## Recursos adicionados na v0.9.0

### Particle-Mesh Ewald (PME)

A classe `PME` (`ParticleMeshEwald`) distribui as cargas em uma malha definida nas coordenadas fracionárias da caixa. A parte recíproca é calculada com FFT e interpolação B-spline cardinal de quarta ordem. A matriz da caixa também é usada para obter os vetores recíprocos e transformar as forças da malha de volta para coordenadas cartesianas.

```python
from mdkit import PME, LennardJones

potential = LennardJones(cutoff=2.5) + PME(
    alpha=0.32,
    real_cutoff=4.5,
    mesh=32,             # 32 x 32 x 32 pontos
    coulomb_constant=1.0,
)
```

PME usa condições condutoras por padrão e aceita caixas ortorrômbicas e triclínicas. A partir da v1.3.0, `neutralizing_background=True` permite trabalhar com carga total diferente de zero, adicionando o termo de fundo uniforme. O parâmetro `surface_dielectric` ativa a correção dipolar para uma fronteira esférica com permissividade finita. Para acelerar a soma real, informe `neighbor_skin` ou compartilhe uma `VerletNeighborList`; sem lista, os pares são avaliados diretamente. Compare a energia e as forças com `Ewald` e repita o cálculo com malhas mais finas. As correções intramoleculares 1–2/1–3 e 1–4 são adicionadas desde a v0.9.5 por correções analíticas ao par periódico total.

A classe `PPPM` (`ParticleParticleParticleMesh`) oferece outro cálculo das forças recíprocas. Ela usa diferenciação espectral `ik` na malha e interpola o campo elétrico nas posições das partículas. A PME calcula as forças derivando a energia discreta da malha em relação aos pesos de atribuição. As duas abordagens podem apresentar pequenas diferenças em malhas finitas; use Ewald direta como referência e aumente a resolução até que energia e forças estejam convergidas.

### Parâmetros 1–4 e pares topológicos

`Topology.pairs_at_bond_distance(3)` e `Topology.one_four_pairs` identificam pares separados por exatamente três ligações no grafo molecular. `LennardJones` e `Coulomb` aceitam `one_four_scale`; quando ativado, pares 1–2 e 1–3 são excluídos e pares 1–4 recebem o fator indicado. A escala deve ser definida conforme o campo de força, não é inferida automaticamente.

```python
from mdkit import AtomType, ForceField, Topology

system.topology = Topology.chain(4)
ff = ForceField([AtomType("C", 12.0, 0.0, 3.4, 0.36)])
lj, coulomb = ff.assign_nonbonded(
    system, ["C"] * system.n_particles,
    lj_cutoff=2.5, coulomb_cutoff=2.5,
    lj_14_scale=0.5, coulomb_14_scale=0.8333333333,
)
potential = lj + coulomb
```

Para Lennard-Jones e Coulomb direto, os fatores atuam diretamente na contribuição do par. Em Ewald, PME e PPPM, a v0.9.5 aplica uma correção analítica ao par periódico completo, incluindo a energia, a força e o virial. Os fatores devem vir do campo de força; não são inferidos automaticamente.

### Viscosidade e condutividade térmica

As funções `viscosity_from_stress()` e `thermal_conductivity_from_heat_flux()` calculam autocorrelações por FFT e integrais Green–Kubo cumulativas. A viscosidade recebe o tensor de tensão microscópico intensivo; a condutividade recebe a corrente de calor total extensiva e aplica o prefator $1/(k_B T^2 V)$. O MDkit ainda não constrói esses observáveis automaticamente a partir de todas as classes de potencial.

```python
from mdkit import viscosity_from_stress, thermal_conductivity_from_heat_flux

time_eta, eta_running = viscosity_from_stress(
    stress_tensor, frame_interval=0.01, volume=100.0, temperature=1.0
)
time_k, k_running = thermal_conductivity_from_heat_flux(
    heat_current, frame_interval=0.01, volume=100.0, temperature=1.0
)
```

Os valores são curvas de integral acumulada; o resultado físico deve ser extraído de uma região de platô estável, com análise de blocos e incertezas. A definição de corrente de calor depende dos potenciais, das restrições e da eletrostática de longo alcance.

### Gravação de trajetórias em fluxo

`SimulationEngine.run()` aceita `stream_trajectory_path` quando `save_trajectory_every` está definido. As posições são escritas incrementalmente em `.npy`; velocidades, posições não embrulhadas e tempos são gravados em arquivos companheiros. O resultado mantém arrays `numpy.memmap`, evitando carregar todos os quadros na memória.

```python
result = engine.run(
    100_000,
    save_trajectory_every=100,
    save_velocities=True,
    save_unwrapped_trajectory=True,
    stream_trajectory_path="results/production.npy",
)
```

Use `open_streaming_trajectory("results/production.npy")` para reabrir os arquivos como arrays mapeados em memória. A função não comprime os dados; os arquivos `.npy` podem ocupar mais espaço que um `.npz` comprimido.

### Avaliação direta em blocos

`LennardJones` e `Coulomb` agora têm `block_size` (padrão 256). Sem lista de vizinhos, os pares são gerados em blocos da matriz triangular superior, reduzindo a memória temporária de $O(N^2)$ para aproximadamente $O(BN)$, onde $B$ é o tamanho do bloco. O tempo continua quadrático. Para interações com corte, a `VerletNeighborList` continua sendo a opção de aceleração preferencial.

---

## Recursos adicionados na v0.8.0

### Eletrostática de Ewald

`Ewald` calcula explicitamente as contribuições no espaço real e recíproco. Ele aceita caixas ortorrômbicas e triclínicas: os vetores da rede recíproca são calculados a partir da matriz da caixa. O parâmetro `alpha` controla a divisão entre os espaços real e recíproco; `real_cutoff` limita a soma real e `kmax` define o alcance da soma recíproca explícita. Por padrão, a carga total precisa ser nula. A opção `neutralizing_background=True` adiciona o fundo uniforme para sistemas carregados.

```python
from mdkit import Ewald, LennardJones

potential = LennardJones(cutoff=2.5, exclude_bonded=False) + Ewald(
    alpha=0.35,
    real_cutoff=2.6,
    kmax=6,
)
```

A implementação é uma referência Ewald direta, útil para sistemas pequenos e para conferir os métodos de malha. O custo recíproco cresce com o número de partículas multiplicado pelo número de vetores recíprocos. Para estudar a convergência, varie `alpha`, `real_cutoff` e `kmax` em conjunto; um `kmax` alto não compensa um corte real inadequado.

### Topologia angular e torsional

Os parâmetros são adicionados diretamente à `Topology`, sempre em unidades coerentes com a simulação. Os ângulos e fases estão em radianos.

```python
from mdkit import HarmonicAngle, HarmonicBond, PeriodicTorsion, Topology

topology = Topology()
topology.add_angle(0, 1, 2, force_constant=25.0, theta0=1.91)
topology.add_dihedral(0, 1, 2, 3, force_constant=2.0,
                      multiplicity=3, phase=0.0)
topology.add_improper(0, 1, 2, 3, force_constant=4.0, phi0=0.2)

bonded = HarmonicBond(k=300.0, r0=1.0) + HarmonicAngle() \
         + PeriodicTorsion() + HarmonicImproper()
```

A forma periódica própria é $U(\phi)=k_\phi[1+\cos(n\phi-\delta)]$; a forma imprópria é $U(\phi)=\frac12 k_\phi\,\mathrm{wrap}(\phi-\phi_0)^2$. Cada termo pode receber parâmetros por item na topologia, ou usar um valor padrão do potencial. Os termos torsionais exigem coordenadas 3D e não substituem ainda um conjunto completo de parâmetros biomoleculares.

### Urey–Bradley e Ryckaert–Bellemans

O termo Urey–Bradley atua sobre a distância 1–3 dos átomos terminais de um ângulo. Ele é implementado separadamente de `HarmonicAngle`, para que os dois termos possam ser combinados:

```python
from mdkit import HarmonicAngle, UreyBradley

topology.add_angle(
    0, 1, 2,
    force_constant=25.0,
    theta0=1.91,
    ub_force_constant=12.0,
    ub_distance=1.52,
)
angular = HarmonicAngle() + UreyBradley()
```

`RyckaertBellemans` usa seis coeficientes por diedro próprio. A convenção do MDkit é $U(\phi)=\sum_{n=0}^{5} C_n\cos^n(\phi-\pi)$, com `phi` em radianos:

```python
from mdkit import RyckaertBellemans

topology.add_rb_dihedral(0, 1, 2, 3, [1.0, 0.2, 0.3, 0.1, 0.05, 0.01])
rb = RyckaertBellemans()
```

Os dois potenciais armazenam parâmetros na topologia e podem ser somados a outras interações. As forças foram conferidas por diferenças finitas. A convenção angular deve ser verificada ao importar coeficientes de outro programa ou campo de força.

### Restrições SHAKE/RATTLE e moléculas rígidas

`Topology.add_constraint(i, j, length)` fixa a distância entre duas partículas. Para criar um grupo rígido a partir de uma configuração existente, use `add_rigid_molecule(indices, system)`. O método escolhe um conjunto independente de distâncias: $3N-6$ para um grupo não linear em 3D ou $2N-3$ em 2D.

```python
from mdkit import ConstrainedVelocityVerlet, SimulationEngine

# A configuração inicial de system define a geometria do grupo rígido.
topology.add_rigid_molecule([0, 1, 2, 3], system)
system.topology = topology

integrator = ConstrainedVelocityVerlet(
    tolerance=1e-10,
    max_iterations=100,
)
engine = SimulationEngine(system, potential, integrator, dt=0.001)
result = engine.run(steps=10000, sample_every=20)
```

O SHAKE corrige as posições após o deslocamento temporal. O RATTLE projeta as velocidades para remover a componente relativa ao longo de cada ligação restringida. O integrador prepara também a configuração e as velocidades iniciais. O número de restrições é subtraído dos graus de liberdade usados para calcular a temperatura. `add_rigid_molecule()` cria restrições cinemáticas, mas não adiciona ligações químicas ao grafo usado para exclusões não ligadas; registre também as ligações apropriadas quando seu modelo exigir essas exclusões.

Nesta versão, `ConstrainedVelocityVerlet` é destinado a trajetórias NVE. Não combine esse integrador com Langevin, Nosé–Hoover, barostatos Monte Carlo ou NPH esperando que as restrições sejam aplicadas às variáveis estendidas. Para essas combinações, ainda são necessárias formulações específicas. Grupos rígidos exigem uma geometria de referência não colinear e que caiba dentro do raio de imagem única da caixa.

### Tipos atômicos e campo de força inicial

```python
from mdkit import AtomType, ForceField

force_field = ForceField([
    AtomType("C", mass=12.011, charge=0.0, sigma=3.40, epsilon=0.36),
    AtomType("O", mass=15.999, charge=-0.5, sigma=3.00, epsilon=0.65),
])
lj = force_field.assign(system, ["C", "O", "C", "O"], cutoff=2.5)
```

`assign()` atualiza massa e carga do sistema e retorna um `LennardJones` heterogêneo. A regra padrão é Lorentz–Berthelot ($\sigma_{ij}=(\sigma_i+\sigma_j)/2$, $\epsilon_{ij}=\sqrt{\epsilon_i\epsilon_j}$); a regra geométrica também está disponível. Ligações, ângulos e torsões continuam sendo configurados explicitamente na topologia. A classe `ForceField` não é ainda um leitor de CHARMM, AMBER ou OPLS.

### NPT anisotrópico e caixa flexível

O barostato anisotrópico usa uma matriz simétrica de tensão externa. No modo `diagonal`, cada direção pode ter uma pressão-alvo diferente. No modo `flexible`, são incluídas também deformações de cisalhamento.

```python
import numpy as np
from mdkit import (
    AnisotropicMonteCarloBarostat,
    Langevin,
    LennardJones,
    ParticleSystem,
    SimulationEngine,
)

system = ParticleSystem.lattice(4, density=0.65, temperature=1.0, seed=7)
potential = LennardJones(cutoff=2.4)
thermostat = Langevin(temperature=1.0, gamma=1.0, seed=11)

# Pressões-alvo diferentes em x, y e z (unidades reduzidas).
target_stress = np.diag([0.8, 1.0, 1.2])
barostat = AnisotropicMonteCarloBarostat(
    target_stress=target_stress,
    temperature=1.0,
    interval=25,
    max_strain=0.005,
    mode="diagonal",  # use "flexible" para incluir cisalhamento
    seed=13,
)

result = SimulationEngine(
    system, potential, thermostat, dt=0.002, barostat=barostat,
    sample_pressure_tensor=True,
).run(5000, sample_every=25)

print("Taxa de aceitação:", result.metadata["barostat_acceptance_rate"])
print("Tensor de pressão:", result.pressure_tensor[-1])
```

O tensor de pressão é estimado por diferenças finitas de energia sob pequenas deformações. Cada amostra exige duas avaliações adicionais por componente independente de deformação; por isso, mantenha `sample_pressure_tensor=False` quando o custo extra não for necessário.

### Ensemble NPH

`NPHIntegrator` executa dinâmica com pressão externa e entalpia estendida constantes. Nesta versão, a variação da caixa é isotrópica: os comprimentos e ângulos relativos da célula são preservados. As velocidades armazenadas são velocidades peculiares, sem a parcela de streaming associada à expansão da caixa.

```python
from mdkit import IdealGas, NPHIntegrator, ParticleSystem, SimulationEngine

system = ParticleSystem.lattice(3, density=0.2, temperature=1.0, seed=5)
integrator = NPHIntegrator(pressure=0.15, piston_mass=1000.0)

result = SimulationEngine(
    system, IdealGas(), integrator, dt=1e-4,
).run(2000, sample_every=10)

print("Ensemble:", result.metadata["ensemble"])
print("Entalpia estendida:", result.extended_energy[-1])
print("Desvio relativo:", result.energy_drift())
```

O parâmetro `piston_mass` controla a inércia da variável de caixa e precisa ser testado junto com o passo temporal. `result.energy_drift()` utiliza a entalpia estendida quando ela está disponível.

### Ensemble NPT

O `MonteCarloBarostat` continua disponível para propostas isotrópicas. Para tensões direcionais, `AnisotropicMonteCarloBarostat` aceita uma pressão escalar ou uma matriz simétrica. O modo `diagonal` varia os comprimentos da caixa; `flexible` também permite cisalhamento. Os dois barostatos Monte Carlo devem ser acoplados a um integrador NVT com a mesma temperatura-alvo. Para simulações sem termostato, `NPHIntegrator` usa uma coordenada de volume isotrópica e preserva a forma da célula.

```python
from mdkit import Langevin, LennardJones, MonteCarloBarostat, SimulationEngine

thermostat = Langevin(temperature=1.0, gamma=1.0, seed=22)
barostat = MonteCarloBarostat(pressure=1.0, temperature=1.0,
                              interval=25, max_log_volume_change=0.015, seed=23)
engine = SimulationEngine(system, LennardJones(cutoff=2.5), thermostat,
                          dt=0.002, barostat=barostat)
result = engine.run(10000, sample_every=25)
print(result.volumes)  # volume instantâneo em cada amostra
```

A implementação é isotrópica e não controla independentemente os componentes do tensor de pressão. As propostas de volume são feitas em $\ln V$, com escalonamento homogêneo das coordenadas; as velocidades são preservadas durante a tentativa Monte Carlo.

### Conversão de unidades

`UnitSystem` recebe os valores SI correspondentes a uma unidade de comprimento, energia, massa e carga. Ele fornece `to_si()` e `from_si()` para grandezas dimensionais e calcula escalas derivadas de tempo, força, pressão, velocidade e densidade.

```python
from mdkit import UnitSystem

units = UnitSystem.lennard_jones(
    epsilon_j=1.0e-21, sigma_m=3.4e-10, mass_kg=6.6e-26
)
time_seconds = units.to_si(1.0, "time")
energy_joules = units.to_si(1.0, "energy")
```

O conversor não altera automaticamente as variáveis de uma simulação, portanto a coerência das unidades dos parâmetros continua sob responsabilidade do usuário.

## 5. Arquitetura e Organização do Código

O MDkit foi desenvolvido com uma arquitetura modular, na qual cada componente possui uma responsabilidade específica.

Essa organização facilita a manutenção do código, a implementação de novos algoritmos e a expansão gradual da biblioteca.

### Estrutura do Projeto

```text
MDkit/
│
├── src/
│   └── mdkit/
│       │
│       ├── system/
│       │   └── ParticleSystem, Topology, VerletNeighborList, periodic boundaries
│       │
│       ├── potentials/
│       │   └── LennardJones, Coulomb, Ewald, PME, PPPM, Morse, MorseBond, bonded terms
│       │
│       ├── forcefield.py
│       │   └── AtomType and heterogeneous Lennard-Jones assignment
│       │
│       ├── units.py
│       │   └── Explicit conversion between internal units and SI
│       │
│       ├── integrators/
│       │   └── EulerCromer, Verlet, Leapfrog, VelocityVerlet, LangevinBAOAB, NoseHoover, NPHIntegrator
│       │
│       ├── properties/
│       │   └── energies, temperature, pressure, pressure_tensor, momentum
│       │
│       ├── analysis/
│       │   └── radial distribution, integrator comparison, Maxwell-Boltzmann PDFs,
│       │       transport (MSD, VACF, diffusion coefficient), bonded (moléculas, Rg)
│       │
│       ├── simulation/
│       │   ├── SimulationEngine
│       │   ├── MonteCarloBarostat
│       │   └── AnisotropicMonteCarloBarostat
│       │
│       ├── io/
│       │   └── save/load results with metadata
│       │
│       └── visualization/
│           └── Matplotlib helpers
│
├── examples/
├── docs/
├── tests/
├── CHANGELOG.md
├── LICENSE
└── pyproject.toml
```

### Princípios de Desenvolvimento

A arquitetura foi pensada para manter baixo acoplamento entre os módulos:

- **Potenciais:** responsáveis pelo cálculo das energias e forças, sem depender da evolução temporal.
- **Integradores:** responsáveis pela atualização das posições e velocidades, sem depender da forma funcional de um potencial específico.
- **Propriedades:** responsáveis pelo cálculo das grandezas físicas do sistema.
- **Análises:** responsáveis pelo processamento das trajetórias e extração de informações estruturais.
- **Simulação:** responsável por coordenar os diferentes componentes e executar a dinâmica.

A interface `Potential.compute(system)` permite implementar novos potenciais de interação sem precisar modificar diretamente o integrador ou o motor de simulação.

---

## 6. Validação Numérica e Testes

Os testes automatizados conferem os cálculos com resultados analíticos, diferenças finitas e implementações de referência. Eles também verificam se mudanças na geometria da caixa não alteram a convenção periódica nem deixam pares de fora da lista de vizinhos.

### Testes Implementados

| Categoria | Verificação |
| --- | --- |
| Potencial | Mínimo do potencial em $r=2^{1/6}\sigma$. |
| Energia | Condição $U(\sigma)=0$ e energia analítica de dois corpos. |
| Forças | Comparação com diferenças finitas centrais da energia, incluindo o Lennard-Jones com deslocamento de força. |
| Virial | Comparação com $-dU/d\ln(\lambda)$ durante escalonamento uniforme da caixa. |
| Terceira Lei de Newton | Força resultante total igual a zero. |
| Condições periódicas | Imagem mínima, wrapping e distâncias em caixas cúbicas, ortorrômbicas e triclínicas; invariância sob translações por vetores de rede. |
| Ensemble NVE | Conservação da energia e do momento linear. |
| Ensemble NVT | Relaxação da temperatura em direção ao valor-alvo e flutuações térmicas. |
| Langevin BAOAB | Reprodutibilidade para semente fixa e comportamento do termostato. |
| Nosé–Hoover | Integração NVT, temperatura finita e metadados do termostato de cadeia única. |
| NPT Monte Carlo | Reprodutibilidade de propostas isotrópicas e anisotrópicas, tensões-alvo e persistência dos volumes. |
| NPH | Desvio da entalpia estendida, evolução do volume e dependência com o passo temporal e a massa do pistão. |
| Tensor de pressão | Comparação entre o traço do tensor e a pressão escalar, além de testes de deformação finita. |
| Ewald/PME/PPPM | Referência direta Ewald, convergência de energia e forças dos métodos de malha, derivadas finitas, virial e correções macroscópicas. |
| Pares topológicos 1–4 | Distância no grafo, exclusões 1–2/1–3 e escala de energia/força 1–4 em LJ/Coulomb; correções analíticas equivalentes em Ewald/PME/PPPM, incluindo virial. |
| Transporte coletivo | Autocorrelação por FFT e curvas Green–Kubo para tensão e corrente de calor. |
| Trajetória em fluxo | Escrita `.npy` incremental, arrays memmap, tempos, validação do sidecar, rejeição de arquivos incompletos e análise MSD/VACF diretamente dos arrays mapeados. |
| Avaliação em blocos | Equivalência de energia, forças e virial com lista de vizinhos e avaliação direta.
| Ângulos e torsões | Forças de ângulo, torsão própria e impropriedade contra diferenças finitas. |
| Morse ligado | Energia mínima, forças analíticas e parâmetros por ligação. |
| Tipos atômicos | Mistura de Lennard-Jones heterogêneo, massas/cargas e caminho com lista de vizinhos. |
| Conversão dimensional | Escalas derivadas e conversões de ida e volta. |
| Maxwell-Boltzmann | Normalização das densidades de probabilidade e comparação estatística dos momentos de velocidade. |
| Integradores | Execução e verificação básica dos integradores determinísticos, Langevin BAOAB e Nosé–Hoover. |
| Comparação | Mesmas condições iniciais para todos os integradores e consistência das métricas retornadas. |
| Reversibilidade | Verificação da reversibilidade temporal. |
| Posições não embrulhadas | Reconstrução a partir de quadros embrulhados e acumulação a cada passo, incluindo cruzamentos múltiplos entre quadros salvos e persistência em `.npz`. |
| MSD | Concordância entre o algoritmo FFT e o cálculo direto; $\mathrm{MSD}(t)=\langle v^2\rangle t^2$ exato para partículas livres. |
| VACF | VACF constante para partículas livres e normalização em $C(0)$. |
| Difusão (analítica) | Movimento browniano livre: $D=k_BT/\gamma$, $C(t)/C(0)=e^{-\gamma t}$ e MSD analítico, pelas rotas de Einstein e de Green-Kubo. |
| Difusão (líquido) | Concordância entre MSD e Green-Kubo em um líquido de Lennard-Jones em NVE e presença do lobo negativo da VACF. |
| Lista de vizinhos | Pares candidatos idênticos à busca exaustiva em caixas ortorrômbicas e triclínicas, sem duplicatas; energia, virial e forças contra a busca completa. |
| Topologia | Validação das ligações, exclusões por distância no grafo, moléculas, cópia independente e persistência. |
| Potencial harmônico | Energia e forças analíticas, forças contra diferenças finitas através das fronteiras periódicas, virial contra $-dU/d\ln\lambda$, terceira lei de Newton. |
| Dinâmica de ligações | Período de vibração de um dímero com massas diferentes, $\omega=\sqrt{k/\mu}$, e conservação de energia. |
| Estatística de ligações | Média e variância do comprimento de ligação contra a distribuição de Boltzmann $r^2e^{-k(r-r_0)^2/2T}$ em cadeias ideais. |
| Ligações e Lennard-Jones | Soma de potenciais, exclusão de pares ligados (1-2 e 1-3), lista de vizinhos idêntica à avaliação completa com exclusões e invalidação de caches quando a topologia muda. |
| Compatibilidade | Sistemas ligados com Euler-Cromer, Verlet, Leapfrog, Velocity Verlet e Langevin; os integradores de segunda ordem coincidem; sistemas sem ligações inalterados; potenciais próprios (sem herdar de `Potential`) continuam funcionando. |
| Análise molecular | Cadeia reta atravessando a fronteira: $R_g=a\sqrt{(n^2-1)/12}$ e $R_{ee}=(n-1)a$; `nan` para anéis e ramificações. |
| Correções de cauda | Fórmulas 2D e 3D contra integrais numéricas. |
| Passo temporal | Redução das flutuações de energia aproximadamente proporcional a $\Delta t^2$ quando o passo é reduzido pela metade. |
| Distribuição radial | Comportamento próximo de $g(r)=1$ para gás ideal em 2D e 3D. |
| Estrutura de líquidos | Verificação da organização estrutural de um fluido de Lennard-Jones em $\rho^*=0.8$. |
| Reprodutibilidade | Comparação de resultados com sementes aleatórias fixas. |
| Entrada e saída | Verificação da integridade dos dados após exportação e carregamento. |

### Executando os Testes

Na raiz do projeto, execute:

```bash
pytest
```

A suíte de testes permite identificar inconsistências matemáticas e computacionais durante o desenvolvimento, contribuindo para uma implementação mais confiável.

---

## Recursos de estabilização introduzidos na v0.9.5

### Correções topológicas em Ewald, PME e PPPM

`Ewald` e `ParticleMeshEwald` agora aceitam `exclude_bonded`, `exclusion_depth` e `one_four_scale`. As exclusões 1–2/1–3 e as escalas 1–4 são aplicadas por uma correção analítica ao par periódico completo, independentemente de o par estar dentro do corte real. A correção usa a distância mínima entre as partículas e é incluída na energia, força e virial. O padrão exclui pares separados por até dois vínculos; `exclude_bonded=False` preserva a interação completa anterior. Correções de superfície e fundos neutralizantes para células com carga líquida continuam indisponíveis. O suporte a caixas ortorrômbicas e triclínicas foi acrescentado na v1.1.0.

Exemplo:

```python
potential = ParticleMeshEwald(
    alpha=0.32,
    real_cutoff=4.5,
    mesh=32,
    exclusion_depth=2,
    one_four_scale=0.5,
)
```

### Análise de trajetórias armazenadas em fluxo

O dicionário retornado por `open_streaming_trajectory()` pode ser passado diretamente para `mean_squared_displacement()` e `velocity_autocorrelation()`. O leitor usa arrays `numpy.memmap`, valida o sidecar e rejeita arquivos marcados como incompletos. O escritor valida dimensões, valores finitos e tempos estritamente crescentes antes de gravar cada quadro.

```python
stream = open_streaming_trajectory("results/production.npy")
time, msd = mean_squared_displacement(stream, remove_com=False)
time, vacf = velocity_autocorrelation(stream, remove_com=False)
```

A análise MSD/VACF requer quadros uniformemente espaçados. Uma trajetória com caixa variável requer tratamento específico para as caixas por quadro; a trajetória contínua armazenada não remove por si só essa limitação.

### Benchmarks

Os scripts em `benchmarks/` comparam o caminho direto com listas de vizinhos, medem PME e PPPM para diferentes malhas e acompanham a construção de Cell Lists ao variar o número de partículas e a densidade. Os relatórios JSON registram ambiente e parâmetros. Os benchmarks não são testes de desempenho absoluto nem impõem limites rígidos dependentes do hardware.

### Integridade de arquivos

`StreamingTrajectoryWriter.abort()` registra a gravação interrompida. `open_streaming_trajectory()` não interpreta uma gravação parcial como um resultado concluído e impede que nomes de arquivos presentes no sidecar escapem do diretório da trajetória.

## 7. Limitações da Versão Atual

A API pública da série 1.x está documentada neste repositório. Os testes cobrem os caminhos numéricos implementados, a geometria periódica e a integridade dos arquivos. Antes de publicar uma versão, execute a suíte localmente e na CI. A aprovação dos testes não valida automaticamente qualquer campo de força ou protocolo de simulação.

### Situação das prioridades anteriores

| Tema | Situação na v1.5.0 |
| --- | --- |
| Construção da lista de vizinhos | Cada par de células é visitado uma vez; os blocos temporários têm tamanho limitado e não há deduplicação global com `np.unique`. Em uma região densa, a própria quantidade de pares próximos ainda pode crescer quadraticamente. |
| Listas por interação | `NeighborListManager` mantém listas separadas por nome de interação, cutoff e skin. O compartilhamento explícito de uma única lista continua disponível. |
| Atualização de Verlet | Regra adaptativa baseada na soma dos dois maiores deslocamentos; `adaptive=False` recupera o critério conservador `2 * max_displacement <= skin`. |
| Exclusões topológicas | Mantidas as chaves lineares; avaliação LJ/Coulomb direta em blocos; correções 1–2/1–3 e 1–4 também aplicadas a Ewald/PME/PPPM. |
| Continuidade no corte LJ | `force_shift=True` torna energia e força contínuas; os testes cobrem também parâmetros heterogêneos por partícula. |
| MSD e trajetórias embrulhadas | A trajetória contínua acumula deslocamentos a cada passo e acompanha deformações isotrópicas, anisotrópicas e de cisalhamento aceitas pelo barostato. Cada deslocamento precisa permanecer dentro do raio de imagem mínima da caixa. |
| Ewald, PME e PPPM | Os três métodos aceitam caixas 3D ortorrômbicas e triclínicas. PPPM usa diferenciação espectral `ik`; fundo neutralizante e correção dipolar de superfície esférica são configuráveis. |
| Ensemble NPT | Barostato isotrópico e barostato anisotrópico Monte Carlo. O modo flexível amostra cisalhamentos por propostas de deformação simétrica. |
| Ensemble NPH | Dinâmica isotrópica de Hamiltoniano estendido; a forma da caixa permanece fixa. Não há NPH anisotrópico. |
| Nosé–Hoover | Termostato de cadeia única implementado; cadeias estendidas permanecem pendentes. |
| Ângulos e diedros | Ângulo harmônico, torsão própria periódica, torsão imprópria harmônica, Urey–Bradley e Ryckaert–Bellemans implementados. |
| Restrições geométricas | SHAKE/RATTLE disponíveis por `ConstrainedVelocityVerlet`; moléculas rígidas podem ser construídas por distâncias independentes. O suporte está restrito a NVE nesta versão. |
| Morse por ligação | `MorseBond` utiliza parâmetros armazenados individualmente na `Topology`; não há formação/ruptura dinâmica. |
| Tipos atômicos e campos de força | Atribuição de massa/carga, LJ heterogêneo e escalas 1–4 para LJ/Coulomb/Ewald/PME/PPPM; parâmetros bonded por tipo e leitores de topologia permanecem pendentes. |
| Conversão de unidades | `UnitSystem` oferece conversões explícitas entre escalas definidas e SI, incluindo sistemas LJ e atômicos. |
| Transporte coletivo e fluxo | Integrais Green–Kubo de viscosidade e condutividade térmica implementadas para observáveis fornecidos pelo usuário; amostragem automática e análise em fluxo da dinâmica permanecem pendentes. |

- **Complexidade computacional:** a avaliação direta de LJ e Coulomb continua $O(N^2)$, mas usa blocos para limitar a memória temporária. Com listas de vizinhos, a construção por células se aproxima de $O(N+K)$ em sistemas homogêneos, sendo $K$ o número de pares candidatos. A lista armazena esses pares; em aglomerados densos, $K$ pode voltar a ser $O(N^2)$. PME e PPPM usam FFT 3D, com custo de atribuição e interpolação em malha.
- **Eletrostática de longo alcance:** `Ewald`, `PME` e `PPPM` aceitam caixas 3D ortorrômbicas e triclínicas. O fundo neutralizante é opcional e representa um fundo uniforme; a correção de superfície disponível usa uma fronteira esférica e exige neutralidade. PPPM usa forças por diferenciação espectral, enquanto PME deriva as forças da energia de malha. Compare os dois com Ewald e teste `alpha`, `real_cutoff`, `kmax` e a resolução da malha em conjunto.
- **Ensembles NPT e NPH:** `AnisotropicMonteCarloBarostat` usa uma medida uniforme nos componentes independentes da deformação logarítmica e inclui o jacobiano configuracional $N\,\mathrm{tr}(E)$. A energia de trabalho externa é integrada ao longo da deformação; para tensão hidrostática ela reduz a $P\,\Delta V$. O modo flexível é uma amostragem Monte Carlo de deformações, não uma dinâmica de Parrinello–Rahman. `NPHIntegrator` implementa somente a dinâmica isotrópica de Hamiltoniano estendido. Não há ainda NPH anisotrópico nem barostato determinístico NPT flexível. Massa do pistão, passo temporal, amplitude de deformação e frequência de propostas precisam ser testados para cada sistema.
- **Termostatos:** `LangevinBAOAB` e `NoseHoover` (cadeia de comprimento 1) estão disponíveis. O Nosé–Hoover de cadeia única pode não ser ergódico em sistemas pequenos ou quase harmônicos; cadeias Nosé–Hoover e comparação estatística dedicada de termostatos estocásticos ainda não estão implementadas.
- **Interações ligadas:** estão implementados `HarmonicBond`, `MorseBond`, `HarmonicAngle`, `PeriodicTorsion`, `HarmonicImproper`, `UreyBradley` e `RyckaertBellemans`. SHAKE/RATTLE e grupos rígidos são suportados por `ConstrainedVelocityVerlet` em NVE. A combinação com termostatos, barostatos e NPH ainda não está implementada; CMAP, ligações reativas e atribuição automática de múltiplos termos torsionais por tipo também permanecem pendentes.
- **Morse associado à topologia:** `MorseBond` usa parâmetros `r0`, `morse_depth` e `morse_alpha` armazenados por ligação. O potencial não cria nem rompe ligações; a conectividade permanece fixa.
- **Tipos atômicos e campos de força:** `AtomType` e `ForceField` atribuem massa, carga, sigma e epsilon por partícula e calculam mistura LJ. Pares 1–2/1–3 podem ser excluídos e pares 1–4 escalados em LJ, Coulomb direto, Ewald, PME e PPPM. Ainda não há biblioteca de resíduos, templates, atribuição bonded por tipo, geração automática de parâmetros, leitores ITP/TOP/PRMTOP/PSF ou implementação completa de AMBER/CHARMM/OPLS.
- **Condições periódicas:** caixas ortorrômbicas e triclínicas são suportadas. Para uma geometria muito inclinada, o MDkit limita a busca exata de imagens e do menor vetor de rede; nesses casos, use uma representação equivalente com vetores de rede reduzidos. Cada corte de interação precisa respeitar o raio de imagem mínima calculado a partir da rede.
- **Unidades:** `UnitSystem` converte explicitamente grandezas entre as unidades internas e SI, com convenções de Lennard-Jones e atômicas. O motor continua sem associar automaticamente uma unidade a cada parâmetro; cargas, constante de Coulomb e parâmetros de energia/comprimento devem ser fornecidos em um sistema dimensional coerente.
- **Análise de transporte:** além de MSD/VACF, há estimadores Green–Kubo para viscosidade e condutividade térmica a partir de tensão e corrente de calor fornecidas pelo usuário. O MDkit não calcula automaticamente o tensor de tensão microscópico completo nem a corrente de calor para qualquer combinação de potenciais; difusão coletiva, fatores de estrutura dinâmicos e transporte sob fluxo macroscópico permanecem pendentes. A gravação em fluxo está disponível por arquivos `.npy` mapeados em memória, sem compressão.
- **Comparação e validação:** a comparação entre integradores permanece voltada principalmente a métodos determinísticos. Para métodos estocásticos e NPT são necessárias múltiplas sementes, avaliação de distribuições estacionárias, correlação temporal e análise de incerteza por blocos.

O MDkit continua voltado a sistemas simples e de pequeno a médio porte, além do desenvolvimento e da validação de algoritmos. PME e PPPM exigem testes de convergência da malha e não incluem todos os recursos encontrados em campos de força biomoleculares. A correção de superfície disponível é para fronteira esférica; sistemas com outras geometrias macroscópicas precisam de tratamento específico. As rotinas Green–Kubo recebem os observáveis microscópicos do usuário e não calculam automaticamente o tensor de tensão ou a corrente de calor. O barostato flexível atual faz propostas Monte Carlo e não integra as equações de movimento de Parrinello–Rahman. O integrador NPH é isotrópico; ainda não há NPH anisotrópico ou dinâmica determinística geral de célula flexível. A pressão e as dimensões instantâneas continuam flutuando durante a simulação.

## 8. Roadmap de Desenvolvimento

O MDkit cresce por versões pequenas, cada uma acompanhada de testes e documentação. A v1.0.0 estabeleceu a API pública, a v1.1.0 ampliou as geometrias periódicas, a v1.2.0 revisou as listas de vizinhos, a v1.3.0 acrescentou PPPM e correções eletrostáticas configuráveis, a v1.4.0 ampliou os ensembles e o controle da caixa, e a v1.5.0 acrescentou restrições geométricas e novos potenciais ligados. As versões seguintes da série 1.x devem preservar a interface documentada, exceto quando uma correção de comportamento exigir uma mudança anunciada.

| Versão | Funcionalidades |
| --- | --- |
| **0.1.0** | Sistemas de partículas, potencial de Lennard-Jones, Velocity Verlet, ensemble NVE e análises básicas. |
| **0.2.0** | Euler-Cromer, Verlet e Leapfrog, além de ferramenta de comparação entre métodos. |
| **0.3.0** | Implementação do termostato de Langevin com BAOAB, simulações no ensemble NVT e validação da distribuição de velocidades de Maxwell-Boltzmann. |
| **0.4.0** | Deslocamento quadrático médio (MSD), função de autocorrelação de velocidades (VACF) e coeficiente de difusão, com lista de vizinhos de Verlet opcional. |
| **0.5.0** | Potencial harmônico e implementação de partículas ligadas, com topologia de ligações, combinação de potenciais e análise molecular. |
| **0.6.0** | Cargas por partícula, potencial Coulombiano e Morse, e lista de Verlet compartilhável entre potenciais não ligados. |
| **0.7.0** | Construção de listas de vizinhos por células periódicas, deslocamento de força opcional no Lennard-Jones e salvamento de trajetórias não embrulhadas durante a integração. |
| **0.8.0** | Ângulos e diedros, Morse por ligação, soma Ewald direta, barostato NPT Monte Carlo, termostato Nosé–Hoover de cadeia única, tipos atômicos com LJ heterogêneo e conversão dimensional explícita. |
| **0.9.0** | PME por FFT, pares 1–4 para LJ/Coulomb direto, Green–Kubo de viscosidade/condutividade térmica, gravação de trajetórias em fluxo e avaliação de pares em blocos. |
| **0.9.5** | Correções topológicas em Ewald/PME, análise direta de trajetórias em fluxo, validação robusta da persistência e benchmarks reproduzíveis. |
| **1.0.0** | API pública estável, documentação de referência, validação científica, política de compatibilidade, integridade reforçada de trajetórias em fluxo e benchmarks reproduzíveis. |
| **1.1.0** | Caixas ortorrômbicas e triclínicas, matriz de rede, wrapping e imagem mínima para geometrias gerais, listas de vizinhos em coordenadas fracionárias, Ewald/PME com rede recíproca geral e testes de consistência periódica. |
| **1.2.0** | Otimização das Cell Lists com percurso único de pares de células, blocos de tamanho limitado para células densas, `NeighborListManager` para listas por classe de interação, atualização adaptativa pelo deslocamento das partículas e benchmarks em diferentes tamanhos e densidades. |
| **1.3.0** | PPPM com diferenciação espectral `ik`, testes PME/PPPM em caixas ortorrômbicas e triclínicas, fundo neutralizante uniforme opcional, correção dipolar de superfície para fronteira esférica e testes de convergência contra Ewald direta. |
| **1.4.0** | Barostato anisotrópico Monte Carlo, controle de tensão tensorial, propostas flexíveis de deformação da célula, tensor de pressão por diferenças finitas e integrador NPH isotrópico com Hamiltoniano estendido. |
| **1.5.0** | SHAKE/RATTLE em Velocity Verlet restrito para NVE, restrições de distância e grupos rígidos não lineares, potenciais Urey–Bradley e Ryckaert–Bellemans, com persistência e testes de forças/conservação. |

As próximas versões devem ampliar os modelos físicos e os métodos numéricos sem perder de vista o tamanho e a proposta didática do projeto.

---

## 9. Licença

Este projeto é distribuído sob a **Licença MIT**, permitindo sua utilização, modificação e distribuição conforme os termos estabelecidos no arquivo [`LICENSE`](LICENSE).

Consulte o arquivo [`LICENSE`](LICENSE) para obter mais informações.

---

**MDkit — Understanding Molecular Dynamics from the Inside (of my ... heart)**
