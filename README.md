# MDkit — Classical Molecular Dynamics in Python

**Autor:** Abraham Contreras

> **Biblioteca modular em Python para construção, execução e análise de simulações de Dinâmica Molecular clássica.**

---

## Visão Geral do Projeto

O **MDkit** é uma biblioteca científica desenvolvida em Python para implementar os principais fundamentos computacionais da Dinâmica Molecular clássica (*Molecular Dynamics — MD*).

A proposta é construir uma implementação própria, modular e didática dos algoritmos fundamentais de MD, permitindo compreender como um motor de simulação funciona internamente, desde a definição das partículas e dos potenciais de interação até a integração das equações de movimento e a análise das propriedades físicas do sistema.

O projeto não tem como objetivo competir com softwares consolidados, como LAMMPS ou OpenMM, mas oferecer uma implementação menor, organizada e testável, voltada especialmente para estudantes, pesquisadores e interessados em computação científica.

- **Linguagem:** Python 3.9+
- **Biblioteca numérica:** NumPy.
- **Visualização:** Matplotlib.
- **Testes:** pytest.
- **Modelos de interação:** Lennard-Jones, Coulomb, Ewald, Morse par a par, Morse de ligação, ligações harmônicas, ângulos harmônicos e torsões próprias/impróprias.
- **Ensembles implementados:** NVE, NVT e NPT isotrópico por barostato Monte Carlo.
- **Dimensionalidade:** Sistemas bidimensionais (2D) e tridimensionais (3D).
- **Licença:** MIT.

![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green) ![Status](https://img.shields.io/badge/status-stable%20v1.0.0-brightgreen)

---

## 1. Funcionalidades Implementadas — v1.0.0

A versão 1.0.0 consolida os recursos físicos e computacionais desenvolvidos até a v0.9.5 e estabelece a primeira API pública estável do MDkit. Além das correções topológicas para Ewald/PME, análise de trajetórias em fluxo e validações de persistência, esta versão formaliza os imports públicos, amplia a documentação técnica, reforça a integridade de arquivos e fornece benchmarks reproduzíveis com aquecimento e saída JSON. A versão 0.9.0 ampliou a eletrostática periódica com Particle-Mesh Ewald (PME) por FFT, introduziu estimadores Green–Kubo para viscosidade e condutividade térmica e permitiu gravar trajetórias diretamente em arquivos NumPy mapeados em memória. Também foram adicionados escalonamentos explícitos de interações 1–4 para Lennard-Jones e Coulomb em pares de alcance finito, identificação de pares por distância topológica e avaliação direta em blocos para limitar o uso de memória. As funcionalidades da versão 0.8.0 — termos angulares/torsionais, NPT isotrópico, Nosé–Hoover, Morse ligado, tipos atômicos e conversão dimensional — foram preservadas.

| Funcionalidade | Descrição |
| --- | --- |
| Sistemas de partículas | Construção de sistemas em 2D e 3D. |
| Potencial de Lennard-Jones | Cálculo de energia potencial e forças, com deslocamento de energia ou deslocamento de força opcional no corte. |
| Condições periódicas de contorno | Implementação da convenção da imagem mínima (*Minimum Image Convention*). |
| Potencial truncado e deslocado | Aplicação de raio de corte com deslocamento da energia. |
| Integração temporal | Euler-Cromer, Verlet de posição, Leapfrog, *Velocity Verlet*, Langevin BAOAB e Nosé–Hoover de cadeia única. |
| Comparação de integradores | Execução controlada dos métodos a partir das mesmas condições iniciais, com métricas de energia, temperatura, momento linear e tempo de execução. |
| Ensemble NVE | Simulações com número de partículas, volume e energia constantes. |
| Termostato de Langevin | Controle térmico estocástico por meio do esquema de integração BAOAB. |
| Ensemble NVT | Simulações com número de partículas, volume e temperatura-alvo controlados estatisticamente por Langevin ou Nosé–Hoover. |
| Ensemble NPT | Barostato isotrópico Monte Carlo acoplado a um integrador NVT; volume e pressão são amostrados por propostas Metropolis em $`\ln V`$. |
| Distribuição de Maxwell-Boltzmann | Funções de densidade de probabilidade para componentes de velocidade e módulo da velocidade em 2D e 3D. |
| Propriedades físicas | Energia cinética, potencial e total, temperatura, pressão e momento linear. |
| Análise estrutural | Cálculo da função de distribuição radial g(r). |
| Deslocamento quadrático médio | MSD médio sobre partículas e origens de tempo (via FFT), com reconstrução periódica ou uso de posições não embrulhadas salvas a cada passo de integração. |
| Autocorrelação de velocidades | VACF média sobre partículas e origens de tempo, com normalização opcional. |
| Coeficiente de difusão | Relação de Einstein (MSD) e relação de Green-Kubo (VACF), com janela configurável e erro padrão sobre partículas. |
| Transporte coletivo (Green–Kubo) | `viscosity_from_stress()` e `thermal_conductivity_from_heat_flux()` calculam integrais de autocorrelação de tensor de tensão e corrente de calor fornecidos pelo usuário. |
| Lista de vizinhos de Verlet | Lista reutilizável para Lennard-Jones, Coulomb e Morse, construída por células periódicas em 2D e 3D; pode ser independente ou compartilhada. |
| Avaliação direta em blocos | Lennard-Jones e Coulomb processam pares por blocos para limitar memória temporária sem alterar o custo assintótico $`O(N^2)`$. |
| Topologia de ligações | Classe `Topology`: pares ligados com $`k`$ e $`r_0`$ por ligação, construtores de cadeias e anéis, moléculas (componentes conexos) e exclusões por distância na topologia. |
| Potenciais ligados | `HarmonicBond`, `HarmonicAngle`, `PeriodicTorsion` e `HarmonicImproper`, com termos armazenados na `Topology`. |
| Morse ligado | `MorseBond` com profundidade e largura por ligação ou valores padrão do potencial. |
| Interações coulombianas | `Coulomb`: potencial $`k_e q_i q_j / r`$, cargas por partícula e deslocamento da energia e da força no corte. |
| Potencial de Morse | `Morse`: interação par a par anharmônica com profundidade, largura e distância de equilíbrio configuráveis. |
| Eletrostática periódica | `Ewald` como referência direta e `PME`/`ParticleMeshEwald` com atribuição B-spline de quarta ordem, FFT 3D, forças e virial para células cúbicas 3D neutras. |
| Tipos atômicos | `AtomType` e `ForceField` atribuem massa/carga e parâmetros LJ heterogêneos por partícula; mistura Lorentz–Berthelot ou geométrica. |
| Conversão de unidades | `UnitSystem` converte grandezas entre unidades internas e SI, com construtores para unidades reduzidas de Lennard-Jones e atômicas. |
| Cargas por partícula | `ParticleSystem(..., charges=...)`; sistemas antigos recebem cargas nulas por padrão. |
| Combinação de potenciais | `CompositePotential` e o operador `+`: `LennardJones() + HarmonicBond()` funciona com todos os integradores e ensembles. |
| Exclusão e escala de pares ligados | Lennard-Jones e Coulomb suportam exclusões topológicas e escala opcional de pares 1–4 (`one_four_scale`); o `ForceField` pode montar os dois potenciais não ligados. |
| Construção de sistemas ligados | `ParticleSystem.chains()` cria cadeias poliméricas em rede, sem sobreposição. |
| Análise molecular | Comprimentos de ligação, moléculas inteiras através das fronteiras periódicas, centro de massa, raio de giro e distância extremo a extremo. |
| Aviso de passo temporal | O `SimulationEngine` avisa quando $`\omega_{\max}\,\Delta t`$ é grande demais para as ligações mais rígidas. |
| Correções de cauda do LJ | `tail_energy_per_particle()` e `tail_pressure()` em 2D e 3D, aplicadas apenas quando solicitadas. |
| Reprodutibilidade | Condições iniciais com sementes aleatórias controladas. |
| Exportação de dados | Armazenamento `.npz` convencional ou gravação incremental em `.npy` por `stream_trajectory_path`, com arrays mapeados em memória. |

As simulações utilizam unidades reduzidas, considerando:

```math
\varepsilon = \sigma = m = k_B = 1
```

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

### Documentação da versão 1.0.0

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

O potencial de Lennard-Jones utiliza um raio de corte de $`2.5\sigma`$, enquanto o passo de integração temporal é definido como $`0.004`$ unidades reduzidas.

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

A função `energy_drift()` permite avaliar a conservação da energia total durante a simulação. Já a função de distribuição radial $`g(r)`$ fornece informações sobre a organização estrutural das partículas.

### Resultado da Simulação

![NVE run](docs/lj_nve.png)

*Exemplo de evolução da energia durante uma simulação no ensemble NVE.*

Para outros exemplos de utilização, consulte a pasta `examples/` do repositório.

---

## 4. Fundamentos Físicos e Algoritmos

### 4.1. Potencial de Lennard-Jones

O potencial de Lennard-Jones descreve a interação entre pares de partículas considerando contribuições atrativas e repulsivas.

Sua expressão matemática é:

```math
U(r) = 4\varepsilon \left[ \left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6} \right]
```

Em que:

- $`U(r)`$: energia potencial de interação.
- $`r`$: distância entre as partículas.
- $`\varepsilon`$: profundidade do poço de potencial.
- $`\sigma`$: distância na qual o potencial é nulo.

A força entre duas partículas é obtida pelo gradiente negativo do potencial:

```math
F(r) = \frac{24\varepsilon}{r} \left[ 2\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6} \right]
```

Na implementação atual, o potencial é truncado e deslocado em relação à energia no raio de corte, garantindo continuidade da energia no limite de interação.

O raio de corte padrão é:

```math
r_c = 2.5\,\sigma
```

Não é aplicada correção de cauda (*tail correction*) nesta versão.

### 4.2. Integração Temporal

A versão 0.3.0 disponibiliza quatro integradores determinísticos e o integrador estocástico Langevin BAOAB. Todos implementam a mesma interface e podem ser utilizados pelo `SimulationEngine`, sem alterações no potencial de interação ou no restante do motor.

#### Euler-Cromer

O método Euler-Cromer, também conhecido como Euler semi-implícito, atualiza primeiro as velocidades e utiliza os novos valores para atualizar as posições:

```math
\mathbf{v}_{n+1} = \mathbf{v}_n + \mathbf{a}_n \,\Delta t
```

```math
\mathbf{r}_{n+1} = \mathbf{r}_n + \mathbf{v}_{n+1} \,\Delta t
```

É um método de primeira ordem, simples e computacionalmente econômico. Sua estrutura semi-implícita costuma ser mais adequada a problemas mecânicos do que a atualização explícita de Euler, mas sua precisão temporal é inferior à dos métodos de segunda ordem.

#### Verlet de posição

O Verlet clássico atualiza as posições a partir de duas configurações consecutivas:

```math
\mathbf{r}_{n+1} = 2\,\mathbf{r}_n - \mathbf{r}_{n-1} + \mathbf{a}_n \,\Delta t^2
```

Como as velocidades não aparecem explicitamente nessa expressão, o MDkit as reconstrói para que propriedades como energia cinética e temperatura possam ser calculadas nos instantes inteiros:

```math
\mathbf{v}_{n+1} \approx \frac{\mathbf{r}_{n+1} - \mathbf{r}_n}{\Delta t} + \frac{\Delta t}{6} \left( 2\,\mathbf{a}_{n+1} + \mathbf{a}_n \right)
```

O integrador mantém internamente as posições não embrulhadas (*unwrapped*). Isso evita que a passagem de uma partícula pela fronteira periódica seja interpretada como um deslocamento artificialmente grande.

#### Leapfrog

No método Leapfrog, as velocidades são armazenadas em instantes intermediários, defasadas em meio passo em relação às posições:

```math
\mathbf{v}_{n+1/2} = \mathbf{v}_{n-1/2} + \mathbf{a}_n \,\Delta t
```

```math
\mathbf{r}_{n+1} = \mathbf{r}_n + \mathbf{v}_{n+1/2} \,\Delta t
```

Essa organização permite atualizar posições e velocidades alternadamente. Para manter compatibilidade com as propriedades termodinâmicas do motor, o MDkit também calcula e disponibiliza as velocidades sincronizadas nos instantes inteiros.

#### Velocity Verlet

O *Velocity Verlet* atualiza primeiro as posições e as velocidades intermediárias, recalcula as forças e conclui a atualização das velocidades:

```math
\mathbf{r}_{n+1} = \mathbf{r}_n + \mathbf{v}_n \,\Delta t + \tfrac{1}{2}\,\mathbf{a}_n \,\Delta t^2
```

```math
\mathbf{v}_{n+1} = \mathbf{v}_n + \tfrac{1}{2} \left( \mathbf{a}_n + \mathbf{a}_{n+1} \right) \Delta t
```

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

```math
T = \frac{2K}{N_f \, k_B}
```

Em que $`K`$ representa a energia cinética total e $`N_f`$ o número de graus de liberdade.

Para as simulações NVE existentes, o MDkit mantém a convenção de remover os graus de liberdade associados ao momento linear total:

```math
N_f = dN - d
```

No integrador de Langevin, o ruído atua independentemente em todas as componentes de velocidade e o momento do centro de massa não é restringido. Por isso, a temperatura reportada no ensemble NVT utiliza:

```math
N_f = dN
```

O motor seleciona a contagem de graus de liberdade de acordo com o integrador utilizado.

**Pressão:**

```math
P = \frac{2K + W}{d\,V}
```

Em que o termo virial é definido por:

```math
W = \sum_{i<j} \mathbf{r}_{ij} \cdot \mathbf{F}_{ij}
```

Sendo $`d`$ a dimensionalidade do sistema, $`V`$ o volume e $`\mathbf{F}_{ij}`$ a força entre as partículas.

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

```math
m_i \frac{d\mathbf{v}_i}{dt} = \mathbf{F}_i - m_i \gamma \, \mathbf{v}_i + \mathbf{R}_i(t)
```

Em que $`m_i`$ é a massa da partícula, $`\mathbf{F}_i`$ é a força conservativa, $`\gamma`$ é o coeficiente de atrito e $`\mathbf{R}_i(t)`$ é uma força aleatória com média nula. A amplitude do ruído está relacionada à temperatura pelo teorema de flutuação-dissipação:

```math
\left\langle R_{i,\alpha}(t)\, R_{j,\beta}(t') \right\rangle = 2\, m_i \gamma k_B T \; \delta_{ij}\, \delta_{\alpha\beta}\, \delta(t - t')
```

No MDkit, as unidades reduzidas adotam $`k_B = 1`$. A versão 0.3.0 implementa a divisão simétrica BAOAB (B-A-O-A-B), que combina atualizações de força, deslocamento e uma etapa exata de Ornstein-Uhlenbeck para o termostato.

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

```math
f(v_\alpha) = \sqrt{\frac{m}{2\pi k_B T}} \; \exp\!\left( -\frac{m\, v_\alpha^2}{2 k_B T} \right)
```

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

A versão 0.4.0 calcula o coeficiente de **autodifusão** $`D`$ por duas rotas independentes, que devem concordar para um sistema em equilíbrio.

**Relação de Einstein**, a partir do deslocamento quadrático médio:

```math
\mathrm{MSD}(\tau) = \left\langle \left| \mathbf{r}_i(t+\tau) - \mathbf{r}_i(t) \right|^2 \right\rangle_{i,t}
```

```math
D = \lim_{\tau \to \infty} \frac{\mathrm{MSD}(\tau)}{2d\,\tau}
```

**Relação de Green-Kubo**, a partir da autocorrelação de velocidades:

```math
C(\tau) = \left\langle \mathbf{v}_i(t) \cdot \mathbf{v}_i(t+\tau) \right\rangle_{i,t}
```

```math
D = \frac{1}{d} \int_0^{\infty} C(\tau)\, d\tau
```

Em ambos os casos, $`d`$ é a dimensionalidade do sistema e a média é feita sobre todas as partículas e sobre **todas** as origens de tempo (janela deslizante), calculada com FFT, com custo $`O(T \log T)`$ no número de quadros $`T`$.

#### Protocolo recomendado

1. **Equilibrar** com Langevin (NVT) na temperatura desejada.
2. **Produzir em NVE** (Velocity Verlet), para que a dinâmica seja newtoniana. O atrito do termostato altera os coeficientes de transporte; por isso `diffusion_coefficient()` emite um aviso quando recebe uma trajetória NVT.
3. **Salvar posições e velocidades** com `save_trajectory_every` e `save_velocities=True`. O espaçamento entre quadros deve ser pequeno o suficiente para que nenhuma partícula se desloque mais que cerca de $`L/4`$ entre dois quadros e para resolver o decaimento da VACF (para o líquido LJ, $`\leq 0{,}04`$).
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

*Líquido de Lennard-Jones ($`N=216`$, $`\rho^*=0{,}8`$, $`\langle T^*\rangle=0{,}981`$, $`r_c=2{,}5\,\sigma`$, 50 000 passos de produção NVE, $`t^*=200`$). À esquerda, o MSD com a janela de ajuste; no centro, a VACF normalizada, com o lobo negativo causado pelo efeito de gaiola; à direita, a integral de Green-Kubo, cujo platô coincide com o valor do MSD.*

Resultado desse exemplo (`examples/06_diffusion.py`):

| Método | $`D^*`$ |
| --- | --- |
| Einstein (MSD) | $`0{,}0626 \pm 0{,}0010`$ |
| Green-Kubo (VACF) | $`0{,}0622 \pm 0{,}0009`$ |

As incertezas são o erro padrão da média sobre as partículas, tratadas como réplicas independentes. Esse critério ignora correlações coletivas e tende a ser otimista; ele não substitui uma análise com várias trajetórias independentes.

#### Validação analítica

Para partículas livres com atrito de Langevin ($`m=1`$), as três grandezas têm solução exata:

```math
D = \frac{k_B T}{\gamma}
```

```math
\frac{C(t)}{C(0)} = e^{-\gamma t}
```

```math
\mathrm{MSD}(t) = 2dD \left[ t - \frac{1 - e^{-\gamma t}}{\gamma} \right]
```

O exemplo `examples/07_free_brownian_validation.py` usa `IdealGas` com Langevin BAOAB ($`T^*=1`$, $`\gamma=1`$) e recupera esses resultados:

| Grandeza | Exato | MDkit |
| --- | --- | --- |
| $`D^*`$ (Einstein) | 1,000 | $`0{,}976 \pm 0{,}018`$ |
| $`D^*`$ (Green-Kubo) | 1,000 | $`0{,}971 \pm 0{,}017`$ |

![Validação com movimento browniano livre](docs/free_brownian_validation.png)

Dois testes adicionais são exatos, sem tolerância estatística: partículas livres em NVE têm $`\mathrm{MSD}(t)=\langle v^2\rangle t^2`$ e VACF constante, mesmo depois de atravessar a caixa periódica várias vezes, o que valida a reconstrução das posições não embrulhadas.

#### Cuidados na interpretação

- **Centro de massa.** Em Langevin, o ruído independente em cada partícula faz o centro de massa difundir. `remove_com=True` (padrão) subtrai esse deslocamento; em NVE com momento total nulo, a opção não tem efeito.
- **Efeito de tamanho finito.** $`D`$ depende do tamanho da caixa (em 3D, a correção de Yeh-Hummer cresce com $`1/L`$). Nenhuma correção é aplicada.
- **Janela.** O resultado depende da janela escolhida. `diffusion_from_msd()` avisa quando o MSD não é linear na janela (razão entre as inclinações das duas metades fora de $`[0{,}8;\ 1{,}25]`$).
- **Memória.** Todos os quadros ficam em memória: $`T \times N \times d \times 8`$ bytes para posições e o mesmo para velocidades. Salvar também a trajetória não embrulhada requer memória adicional equivalente à trajetória de posições.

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

A condição passa a ser que o deslocamento real por passo de integração seja menor que $`L/2`$; passos que violem essa condição não podem ser desembrulhados de forma inequívoca por uma convenção de imagem mínima. Em NPT, uma proposta de volume aceita também aplica o mesmo escalonamento afim às coordenadas contínuas. A nova matriz é salva em `.npz` e arquivos antigos continuam compatíveis.

### 4.7. Lista de Vizinhos de Verlet (opcional)

Os potenciais de Lennard-Jones, Coulomb e Morse aceitam `neighbor_skin`, que ativa uma lista de pares com distância menor que $`r_{c,\max} + \text{skin}`$. A lista só é reconstruída quando alguma partícula se desloca mais que $`\text{skin}/2`$ desde a última construção. Cada potencial continua aplicando seu próprio raio de corte e suas próprias exclusões.

Uma lista pode ser criada automaticamente para um único potencial:

```python
potential = LennardJones(cutoff=2.5, neighbor_skin=0.3)
```

Ou compartilhada por vários potenciais não ligados. Nesse caso, seu `cutoff` deve ser igual ou maior que o maior corte físico dos potenciais associados:

```python
from mdkit import Coulomb, LennardJones, VerletNeighborList

shared = VerletNeighborList(cutoff=3.0, skin=0.3)
potential = LennardJones(cutoff=2.5, neighbor_list=shared) + Coulomb(
    cutoff=3.0, neighbor_list=shared
)
```

A lista compartilhada é reconstruída uma única vez e fornece os pares candidatos a todos os potenciais que a utilizam. Os resultados são equivalentes à avaliação completa, salvo diferenças numéricas de arredondamento decorrentes da ordem de soma. A construção usa células periódicas: em distribuições homogêneas, o trabalho acompanha aproximadamente $`N`$ mais o número de pares candidatos, em vez de calcular todas as $`N(N-1)/2`$ distâncias. A complexidade pode voltar a ser quadrática em células muito densas ou sistemas extremamente concentrados. Exige corte físico finito e $`r_{c,\max} + \text{skin} \leq L/2`$. A lista é uma estrutura de candidatos: exclusões topológicas e cortes específicos continuam sendo aplicados por cada potencial.

O caminho de avaliação completa dos potenciais continua disponível e permanece $`O(N^2)`$. Para obter o benefício das células, configure `neighbor_skin` ou compartilhe uma instância de `VerletNeighborList`. As exclusões do Lennard-Jones também são filtradas por chaves de pares, sem criar uma segunda matriz booleana $`N \times N`$ durante a avaliação com lista.

#### Deslocamento de força no Lennard-Jones

Por padrão, `LennardJones` preserva o deslocamento apenas da energia (`shift=True`), que torna $`U(r_c)=0`$, mas deixa uma descontinuidade na força. A opção `force_shift=True` também corrige a inclinação no corte:

```math
U_{fs}(r) = U(r) - U(r_c) + (r - r_c)\, F(r_c)
```

```math
F_{fs}(r) = F(r) - F(r_c)
```

Assim, energia e força tendem continuamente a zero quando $`r \to r_c`$. A opção requer corte finito e tem precedência sobre `shift`; o padrão anterior não muda. As funções de correção de cauda ainda não são válidas para esse potencial modificado e geram `ValueError` quando chamadas com `force_shift=True`.

### 4.8. Partículas Ligadas e Potencial Harmônico

A partir da versão 0.5.0, o MDkit separa dois conceitos: a **topologia** diz *quais* partículas estão conectadas e armazena os parâmetros associados; o **potencial** diz *como* elas interagem. Na versão 0.8.0, essa estrutura foi ampliada para armazenar ligações, ângulos, diedros próprios e diedros impróprios; na 0.9.0, também permite identificar pares por distância topológica para exclusões e escalas 1–4, sem exigir alterações nos integradores.

O potencial harmônico entre duas partículas ligadas, a força e a contribuição ao virial são:

```math
U(r) = \tfrac{1}{2}\, k \,(r - r_0)^2
```

```math
\mathbf{F}_{ij} = -k \,(r - r_0)\, \hat{\mathbf{r}}_{ij}
```

```math
W = \sum_{\text{ligações}} \mathbf{r}_{ij} \cdot \mathbf{F}_{ij} = -\sum_{\text{ligações}} k \,(r - r_0)\, r
```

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

As ligações são as vibrações mais rápidas do sistema. Para um par com massas $`m_1`$ e $`m_2`$:

```math
\omega = \sqrt{\frac{k}{\mu}}, \qquad \mu = \frac{m_1 m_2}{m_1 + m_2}
```

Em uma cadeia longa de massas iguais, $`\omega_{\max} = \sqrt{4k/m}`$. O Velocity Verlet é instável para $`\omega\,\Delta t > 2`$ e impreciso muito antes disso. `HarmonicBond.max_frequency()` calcula uma cota superior de $`\omega_{\max}`$, e o `SimulationEngine` emite um aviso quando $`\omega_{\max}\,\Delta t > 0{,}5`$, sugerindo $`\Delta t \leq 0{,}1/\omega_{\max}`$. Como referência, $`k=100`$ ($`\omega_{\max}=20`$) com $`\Delta t=0{,}003`$ dá $`\omega_{\max}\,\Delta t = 0{,}06`$.

#### Análise de moléculas

```python
from mdkit import bond_lengths, radius_of_gyration, end_to_end_distance, unwrap_molecules

bond_lengths(result.trajectory, system.topology, system.box_size)       # (quadros, ligações)
radius_of_gyration(result.trajectory, system.topology, system.box_size) # (quadros, moléculas)
end_to_end_distance(result.trajectory, system.topology, system.box_size)
```

Essas funções tornam as moléculas inteiras seguindo as ligações através das fronteiras periódicas (`unwrap_molecules`), de modo que o centro de massa e o raio de giro não são distorcidos quando uma cadeia atravessa a caixa. `end_to_end_distance` só é definida para cadeias lineares; anéis e moléculas ramificadas retornam `nan`.

#### Validação

**Dímero.** Duas partículas de massas 1 e 3 ligadas por uma mola ($`k=10`$, $`r_0=1`$) oscilam com $`\omega=\sqrt{k/\mu}=3{,}6515`$. A simulação NVE (`examples/08_harmonic_dimer.py`) reproduz $`r(t)=r_0+A\cos(\omega t)`$ com desvio máximo de $`1{,}2\times10^{-5}`$ e deriva relativa de energia de $`1{,}3\times10^{-5}`$.

![Vibração de um dímero](docs/harmonic_dimer.png)

**Estatística de Boltzmann.** Em cadeias ideais (apenas ligações harmônicas, sem interação não ligada) os comprimentos de ligação são independentes, com distribuição exata:

```math
P(r) \propto r^2 \exp\!\left[ -\frac{k\,(r - r_0)^2}{2 k_B T} \right]
```

Com Langevin ($`k=50`$, $`T^*=1`$), o comprimento médio e a variância $`\langle (r - r_0)^2 \rangle`$ coincidem com a integração numérica dessa distribuição, a $`0{,}03\,\%`$ e $`0{,}5\,\%`$, respectivamente.

**Polímero esferas-e-molas.** O exemplo `examples/09_bead_spring_polymer.py` simula 18 cadeias de 12 contas ($`\rho^*=0{,}6`$, $`k=100`$, $`r_0=1`$, $`T^*=1`$, Langevin) com Lennard-Jones entre as contas não ligadas:

| Grandeza | Resultado |
| --- | --- |
| $`\langle T^*\rangle`$ | 1,004 |
| Comprimento médio da ligação | 0,998 ($`r_0=1`$) |
| $`\langle R_g\rangle`$ (rede inicial → final) | 2,11 → 1,63 |
| $`\langle R_{ee}\rangle`$ | 3,83 |
| $`\langle R_{ee}^2\rangle / \langle R_g^2\rangle`$ | 5,99 |

A razão $`\langle R_{ee}^2\rangle / \langle R_g^2\rangle`$ vale 6 para uma cadeia gaussiana ideal. O resultado é uma verificação qualitativa de uma única trajetória curta com cadeias pequenas, e não um estudo estatístico de escala.

![Polímero esferas-e-molas](docs/bead_spring_polymer.png)

### 4.9. Correções de Cauda do Lennard-Jones

O truncamento em $`r_c`$ ignora as interações de longo alcance. Supondo $`g(r)=1`$ para $`r>r_c`$, as contribuições são (em 3D):

```math
\frac{U_{\mathrm{cauda}}}{N} = \frac{8}{3}\,\pi \rho \varepsilon \sigma^3 \left[ \frac{1}{3}\left(\frac{\sigma}{r_c}\right)^{9} - \left(\frac{\sigma}{r_c}\right)^{3} \right]
```

```math
P_{\mathrm{cauda}} = \frac{16}{3}\,\pi \rho^2 \varepsilon \sigma^3 \left[ \frac{2}{3}\left(\frac{\sigma}{r_c}\right)^{9} - \left(\frac{\sigma}{r_c}\right)^{3} \right]
```

```python
lj = LennardJones(cutoff=2.5)
lj.tail_pressure(density=0.8, dim=3)               # somar à pressão medida
lj.tail_energy_per_particle(density=0.8, dim=3)    # somar à energia SEM deslocamento
```

As fórmulas em 2D também estão disponíveis (`dim=2`) e foram verificadas contra integrais numéricas. As correções **não são aplicadas automaticamente**: o comportamento das simulações existentes não muda. A correção de energia vale para o potencial truncado *sem* deslocamento; a energia deslocada difere dela por uma constante por par dentro do raio de corte. A correção da pressão independe do deslocamento.

### 4.10. Interações Coulombianas e Potencial de Morse

A versão 0.6.0 introduz dois modelos de interação par a par. O primeiro descreve a interação eletrostática entre partículas carregadas; o segundo amplia a biblioteca com um potencial anharmônico de curto alcance.

#### Potencial Coulombiano

A energia potencial entre duas partículas com cargas $`q_i`$ e $`q_j`$ é:

```math
U_{ij}(r) = k_e \, \frac{q_i\, q_j}{r}
```

O módulo radial da força é:

```math
\left| F_{ij}(r) \right| = k_e \, \frac{\left| q_i\, q_j \right|}{r^2}
```

O sinal do produto $`q_i q_j`$ determina o caráter da interação: cargas de mesmo sinal se repelem e cargas de sinais opostos se atraem. As cargas são armazenadas em `ParticleSystem.charges`; quando não são informadas, todas as partículas recebem carga zero.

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

O parâmetro `shift` aceita três opções: `"none"`, que não modifica a expressão; `"energy"`, que subtrai o valor da energia no corte; e `"force"`, que também corrige a inclinação do potencial para que energia e força tendam continuamente a zero em $`r_c`$. Com um corte finito, o deslocamento de força é o padrão. Sem corte (`cutoff=None`), o deslocamento é desativado.

As interações Coulombianas omitem, por padrão, pares ligados diretamente pela topologia (`exclude_bonded=True`). Esse comportamento pode ser alterado com `exclude_bonded=False` ou ampliado com `exclusion_depth`, da mesma forma que no Lennard-Jones.

**Limitação física importante:** `Coulomb` implementa uma soma direta de pares usando a imagem mínima e, opcionalmente, um corte finito. Essa classe isolada não implementa eletrostática periódica de longo alcance. `Ewald` oferece uma referência recíproca explícita e `PME` a alternativa por malha/FFT para células cúbicas 3D neutras. Desde a v0.9.5, ambos aceitam exclusões 1–2/1–3 e escalações 1–4 por correção analítica do par mínimo; PPPM, caixas não cúbicas, correções de superfície e fundo neutralizante continuam pendentes. A forma $`1/r`$ também é usada em sistemas 2D; nesse caso, ela representa a interação Coulombiana tridimensional restrita a um plano, e não o potencial logarítmico de um campo estritamente bidimensional. A constante `coulomb_constant` e as cargas precisam ser expressas em um sistema de unidades consistente; o valor padrão 1 é uma convenção reduzida, não uma conversão automática para unidades SI.

#### Potencial de Morse

O potencial de Morse é uma alternativa anharmônica ao potencial harmônico:

```math
U(r) = D_e \left[ 1 - e^{-a\,(r - r_e)} \right]^2 - D_e
```

Em que $`D_e`$ é a profundidade do poço, $`a`$ controla sua largura e $`r_e`$ é a distância de equilíbrio. Ao contrário do potencial harmônico, a energia de Morse se aproxima de zero quando a distância aumenta, permitindo representar qualitativamente o enfraquecimento e a dissociação de uma interação.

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

---

## Recursos adicionados na v0.9.0

### Particle-Mesh Ewald (PME)

A classe `PME` (`ParticleMeshEwald`) substitui a soma explícita dos vetores recíprocos por atribuição de cargas em uma malha cúbica, transformadas FFT e interpolação B-spline cardinal de quarta ordem. As forças são obtidas derivando a mesma energia de malha, e o virial recíproco usa a derivada analítica do núcleo recíproco sob escala isotrópica da caixa.

```python
from mdkit import PME, LennardJones

potential = LennardJones(cutoff=2.5) + PME(
    alpha=0.32,
    real_cutoff=4.5,
    mesh=32,             # 32 x 32 x 32 pontos
    coulomb_constant=1.0,
)
```

PME exige 3D, caixa cúbica, neutralidade elétrica e condições condutoras. Para sistemas maiores, informe `neighbor_skin` ou uma `VerletNeighborList` para acelerar a soma real; sem lista, a geração direta de pares continua quadrática. `Ewald` continua disponível como implementação de referência para validar parâmetros e convergência. A malha, `alpha` e `real_cutoff` devem ser convergidos em conjunto. Não há ainda tratamento de caixas triclinicas, fundo neutralizante ou correção de superfície. As correções intramoleculares 1–2/1–3 e 1–4 são adicionadas desde a v0.9.5 por correções analíticas ao par periódico total.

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

Para Lennard-Jones e Coulomb direto, os fatores atuam diretamente na contribuição do par. Em Ewald/PME, a v0.9.5 aplica uma correção analítica ao par periódico completo, incluindo a energia, a força e o virial. Os fatores devem vir do campo de força; não são inferidos automaticamente.

### Viscosidade e condutividade térmica

As funções `viscosity_from_stress()` e `thermal_conductivity_from_heat_flux()` calculam autocorrelações por FFT e integrais Green–Kubo cumulativas. A viscosidade recebe o tensor de tensão microscópico intensivo; a condutividade recebe a corrente de calor total extensiva e aplica o prefator $`1/(k_B T^2 V)`$. O MDkit ainda não constrói esses observáveis automaticamente a partir de todas as classes de potencial.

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

`LennardJones` e `Coulomb` agora têm `block_size` (padrão 256). Sem lista de vizinhos, os pares são gerados em blocos da matriz triangular superior, reduzindo a memória temporária de $`O(N^2)`$ para aproximadamente $`O(BN)`$, onde $`B`$ é o tamanho do bloco. O tempo continua quadrático. Para interações com corte, a `VerletNeighborList` continua sendo a opção de aceleração preferencial.

---

## Recursos adicionados na v0.8.0

### Eletrostática de Ewald

`Ewald` exige uma caixa cúbica 3D eletricamente neutra. O parâmetro `alpha` controla a divisão entre os espaços real e recíproco; `real_cutoff` limita a soma real e `kmax` define a malha de vetores inteiros usada na soma recíproca explícita.

```python
from mdkit import Ewald, LennardJones

potential = LennardJones(cutoff=2.5, exclude_bonded=False) + Ewald(
    alpha=0.35,
    real_cutoff=2.6,
    kmax=6,
)
```

A implementação é uma referência Ewald direta, útil para sistemas pequenos e validação. Ela não é PME/PPPM; o custo recíproco cresce com o número de partículas multiplicado pelo número de vetores recíprocos. As cargas devem somar zero. Não é aplicado fundo neutralizante para células carregadas.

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

A forma periódica própria é:

```math
U(\phi) = k_\phi \left[ 1 + \cos(n\phi - \delta) \right]
```

E a forma imprópria é:

```math
U(\phi) = \tfrac{1}{2}\, k_\phi \, \mathrm{wrap}(\phi - \phi_0)^2
```

Cada termo pode receber parâmetros por item na topologia, ou usar um valor padrão do potencial. Os termos torsionais exigem coordenadas 3D e não substituem ainda um conjunto completo de parâmetros biomoleculares.

### Tipos atômicos e campo de força inicial

```python
from mdkit import AtomType, ForceField

force_field = ForceField([
    AtomType("C", mass=12.011, charge=0.0, sigma=3.40, epsilon=0.36),
    AtomType("O", mass=15.999, charge=-0.5, sigma=3.00, epsilon=0.65),
])
lj = force_field.assign(system, ["C", "O", "C", "O"], cutoff=2.5)
```

`assign()` atualiza massa e carga do sistema e retorna um `LennardJones` heterogêneo. A regra padrão é Lorentz–Berthelot:

```math
\sigma_{ij} = \frac{\sigma_i + \sigma_j}{2}, \qquad \epsilon_{ij} = \sqrt{\epsilon_i\, \epsilon_j}
```

A regra geométrica também está disponível. Ligações, ângulos e torsões continuam sendo configurados explicitamente na topologia. A classe `ForceField` não é ainda um leitor de CHARMM, AMBER ou OPLS.

### Ensemble NPT

O `MonteCarloBarostat` realiza propostas isotrópicas de volume e usa o critério de Metropolis. Ele precisa ser acoplado a um integrador canônico (`Langevin` ou `NoseHoover`) e a temperatura do barostato deve coincidir com a temperatura-alvo do termostato.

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

A implementação é isotrópica e não controla independentemente os componentes do tensor de pressão. As propostas de volume são feitas em $`\ln V`$, com escalonamento homogêneo das coordenadas; as velocidades são preservadas durante a tentativa Monte Carlo.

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
│       │   └── LennardJones, Coulomb, Ewald, PME, Morse, MorseBond, bonded terms
│       │
│       ├── forcefield.py
│       │   └── AtomType and heterogeneous Lennard-Jones assignment
│       │
│       ├── units.py
│       │   └── Explicit conversion between internal units and SI
│       │
│       ├── integrators/
│       │   └── EulerCromer, Verlet, Leapfrog, VelocityVerlet, LangevinBAOAB, NoseHoover
│       │
│       ├── properties/
│       │   └── energies, temperature, pressure, momentum
│       │
│       ├── analysis/
│       │   └── radial distribution, integrator comparison, Maxwell-Boltzmann PDFs,
│       │       transport (MSD, VACF, diffusion coefficient), bonded (moléculas, Rg)
│       │
│       ├── simulation/
│       │   ├── SimulationEngine
│       │   └── MonteCarloBarostat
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

A confiabilidade dos resultados depende não apenas da implementação dos algoritmos, mas também da verificação de suas propriedades matemáticas e físicas.

O MDkit utiliza `pytest` para executar testes automatizados que verificam os principais componentes da biblioteca.

### Testes Implementados

| Categoria | Verificação |
| --- | --- |
| Potencial | Mínimo do potencial em $`r=2^{1/6}\sigma`$. |
| Energia | Condição $`U(\sigma)=0`$ e energia analítica de dois corpos. |
| Forças | Comparação com diferenças finitas centrais da energia, incluindo o Lennard-Jones com deslocamento de força. |
| Virial | Comparação com $`-dU/d\ln\lambda`$ durante escalonamento uniforme da caixa. |
| Terceira Lei de Newton | Força resultante total igual a zero. |
| Condições periódicas | Interações entre partículas através das fronteiras periódicas. |
| Ensemble NVE | Conservação da energia e do momento linear. |
| Ensemble NVT | Relaxação da temperatura em direção ao valor-alvo e flutuações térmicas. |
| Langevin BAOAB | Reprodutibilidade para semente fixa e comportamento do termostato. |
| Nosé–Hoover | Integração NVT, temperatura finita e metadados do termostato de cadeia única. |
| NPT Monte Carlo | Reprodutibilidade, propostas de volume, série temporal e persistência de `volumes`. |
| Ewald/PME | Referência direta Ewald, energia/forças PME, derivadas finitas, virial e neutralidade. |
| Pares topológicos 1–4 | Distância no grafo, exclusões 1–2/1–3 e escala de energia/força 1–4 em LJ/Coulomb; correções analíticas equivalentes em Ewald/PME, incluindo virial. |
| Transporte coletivo | Autocorrelação por FFT e curvas Green–Kubo para tensão e corrente de calor. |
| Trajetória em fluxo | Escrita `.npy` incremental, arrays memmap, tempos, validação do sidecar, rejeição de arquivos incompletos e análise MSD/VACF diretamente dos arrays mapeados. |
| Avaliação em blocos | Equivalência de energia, forças e virial com lista de vizinhos e avaliação direta. |
| Ângulos e torsões | Forças de ângulo, torsão própria e impropriedade contra diferenças finitas. |
| Morse ligado | Energia mínima, forças analíticas e parâmetros por ligação. |
| Tipos atômicos | Mistura de Lennard-Jones heterogêneo, massas/cargas e caminho com lista de vizinhos. |
| Conversão dimensional | Escalas derivadas e conversões de ida e volta. |
| Maxwell-Boltzmann | Normalização das densidades de probabilidade e comparação estatística dos momentos de velocidade. |
| Integradores | Execução e verificação básica dos integradores determinísticos, Langevin BAOAB e Nosé–Hoover. |
| Comparação | Mesmas condições iniciais para todos os integradores e consistência das métricas retornadas. |
| Reversibilidade | Verificação da reversibilidade temporal. |
| Posições não embrulhadas | Reconstrução a partir de quadros embrulhados e acumulação a cada passo, incluindo cruzamentos múltiplos entre quadros salvos e persistência em `.npz`. |
| MSD | Concordância entre o algoritmo FFT e o cálculo direto; $`\mathrm{MSD}(t)=\langle v^2\rangle t^2`$ exato para partículas livres. |
| VACF | VACF constante para partículas livres e normalização em $`C(0)`$. |
| Difusão (analítica) | Movimento browniano livre: $`D=k_B T/\gamma`$, $`C(t)/C(0)=e^{-\gamma t}`$ e MSD analítico, pelas rotas de Einstein e de Green-Kubo. |
| Difusão (líquido) | Concordância entre MSD e Green-Kubo em um líquido de Lennard-Jones em NVE e presença do lobo negativo da VACF. |
| Lista de vizinhos | Pares candidatos idênticos à busca exaustiva em 2D/3D, periodicidade, ausência de duplicatas e ausência de matriz global de distâncias; energia, virial e forças contra a busca completa. |
| Topologia | Validação das ligações, exclusões por distância no grafo, moléculas, cópia independente e persistência. |
| Potencial harmônico | Energia e forças analíticas, forças contra diferenças finitas através das fronteiras periódicas, virial contra $`-dU/d\ln\lambda`$, terceira lei de Newton. |
| Dinâmica de ligações | Período de vibração de um dímero com massas diferentes, $`\omega=\sqrt{k/\mu}`$, e conservação de energia. |
| Estatística de ligações | Média e variância do comprimento de ligação contra a distribuição de Boltzmann $`r^2 e^{-k(r-r_0)^2/(2T)}`$ em cadeias ideais. |
| Ligações e Lennard-Jones | Soma de potenciais, exclusão de pares ligados (1-2 e 1-3), lista de vizinhos idêntica à avaliação completa com exclusões e invalidação de caches quando a topologia muda. |
| Compatibilidade | Sistemas ligados com Euler-Cromer, Verlet, Leapfrog, Velocity Verlet e Langevin; os integradores de segunda ordem coincidem; sistemas sem ligações inalterados; potenciais próprios (sem herdar de `Potential`) continuam funcionando. |
| Análise molecular | Cadeia reta atravessando a fronteira: $`R_g=a\sqrt{(n^2-1)/12}`$ e $`R_{ee}=(n-1)a`$; `nan` para anéis e ramificações. |
| Correções de cauda | Fórmulas 2D e 3D contra integrais numéricas. |
| Passo temporal | Redução das flutuações de energia aproximadamente proporcional a $`\Delta t^2`$ quando o passo é reduzido pela metade. |
| Distribuição radial | Comportamento próximo de $`g(r)=1`$ para gás ideal em 2D e 3D. |
| Estrutura de líquidos | Verificação da organização estrutural de um fluido de Lennard-Jones em $`\rho^*=0.8`$. |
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

### Correções topológicas em Ewald e PME

`Ewald` e `ParticleMeshEwald` agora aceitam `exclude_bonded`, `exclusion_depth` e `one_four_scale`. As exclusões 1–2/1–3 e as escalas 1–4 são aplicadas por uma correção analítica ao par periódico completo, independentemente de o par estar dentro do corte real. A correção usa a distância mínima entre as partículas e é incluída na energia, força e virial. O padrão exclui pares separados por até dois vínculos; `exclude_bonded=False` preserva a interação completa anterior. Correções de superfície, caixas não cúbicas e cargas líquidas continuam indisponíveis.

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

Os scripts em `benchmarks/` medem os tempos do caminho direto versus lista de vizinhos e o custo da PME para malhas configuráveis. Eles registram ambiente, parâmetros, repetições e resultados em JSON. Os benchmarks não são testes de desempenho absoluto nem impõem limites rígidos dependentes do hardware.

### Integridade de arquivos

`StreamingTrajectoryWriter.abort()` registra a gravação interrompida. `open_streaming_trajectory()` não interpreta uma gravação parcial como um resultado concluído e impede que nomes de arquivos presentes no sidecar escapem do diretório da trajetória.

## 7. Limitações da Versão Atual

A versão `1.0.0` declara estável a API pública documentada neste repositório. A suíte de testes cobre os principais caminhos numéricos, a integridade de arquivos e os contratos de importação; os testes devem ser executados localmente e na CI antes de cada lançamento. A aprovação dos testes não torna o MDkit equivalente a motores de dinâmica molecular consolidados, nem certifica automaticamente parâmetros de campos de força ou protocolos escolhidos pelo usuário.

### Situação das prioridades anteriores

| Tema | Situação na v1.0.0 |
| --- | --- |
| Construção da lista de vizinhos | A construção por células periódicas da v0.7.0 foi mantida; esta versão não introduz outra estrutura espacial. Células densas ainda podem gerar muitos candidatos. |
| Exclusões topológicas | Mantidas as chaves lineares; avaliação LJ/Coulomb direta em blocos; correções 1–2/1–3 e 1–4 também aplicadas a Ewald/PME. |
| Continuidade no corte LJ | `force_shift=True` torna energia e força contínuas; os testes cobrem também parâmetros heterogêneos por partícula. |
| MSD e trajetórias embrulhadas | A trajetória contínua acumula deslocamentos a cada passo e acompanha o escalonamento afim em movimentos NPT aceitos. O deslocamento por passo ainda precisa ser menor que $`L/2`$. |
| Ewald, PME e PPPM | PME por malha e FFT para caixas cúbicas 3D neutras; correções topológicas analíticas disponíveis; PPPM e variantes avançadas permanecem pendentes. |
| Ensemble NPT | Barostato Monte Carlo isotrópico com propostas de volume em $`\ln V`$; não há barostato anisotrópico. |
| Nosé–Hoover | Termostato de cadeia única implementado; cadeias estendidas permanecem pendentes. |
| Ângulos e diedros | Ângulo harmônico, torsão própria periódica e torsão imprópria harmônica implementados. |
| Morse por ligação | `MorseBond` utiliza parâmetros armazenados individualmente na `Topology`; não há formação/ruptura dinâmica. |
| Tipos atômicos e campos de força | Atribuição de massa/carga, LJ heterogêneo e escalas 1–4 para LJ/Coulomb/Ewald/PME; parâmetros bonded por tipo e leitores de topologia permanecem pendentes. |
| Conversão de unidades | `UnitSystem` oferece conversões explícitas entre escalas definidas e SI, incluindo sistemas LJ e atômicos. |
| Transporte coletivo e fluxo | Integrais Green–Kubo de viscosidade e condutividade térmica implementadas para observáveis fornecidos pelo usuário; amostragem automática e análise em fluxo da dinâmica permanecem pendentes. |

- **Complexidade computacional:** a avaliação direta de LJ e Coulomb continua $`O(N^2)`$, mas agora usa blocos para reduzir o pico de memória temporária de $`O(N^2)`$ para aproximadamente $`O(BN)`$. A `VerletNeighborList` reduz os candidatos para potenciais de alcance finito em sistemas homogêneos. PME usa FFT 3D, mas ainda envolve atribuição e interpolação em malha.
- **Eletrostática de longo alcance:** `Ewald` permanece como referência direta e `PME` usa atribuição B-spline de quarta ordem e FFT. Ambos exigem atualmente sistemas 3D cúbicos e neutros. As exceções 1–2/1–3 e escalas 1–4 são aplicadas por correção analítica do par periódico completo, mas não há PME triclinico, fundo neutralizante ou correção de superfície. Convergir conjuntamente `alpha`, `real_cutoff` e a resolução de malha é obrigatório.
- **Ensemble NPT:** `MonteCarloBarostat` implementa propostas isotrópicas de volume em $`\ln V`$ e critério de Metropolis, acopladas a uma dinâmica NVT. Não há barostato anisotrópico, controle de tensões direcionais, células triclinicas, dinâmica de caixa flexível ou ensemble NPH. O tamanho do passo de volume e a frequência de propostas precisam ser testados para cada sistema.
- **Termostatos:** `LangevinBAOAB` e `NoseHoover` (cadeia de comprimento 1) estão disponíveis. O Nosé–Hoover de cadeia única pode não ser ergódico em sistemas pequenos ou quase harmônicos; cadeias Nosé–Hoover e comparação estatística dedicada de termostatos estocásticos ainda não estão implementadas.
- **Interações ligadas:** estão implementados `HarmonicBond`, `MorseBond`, `HarmonicAngle`, `PeriodicTorsion` e `HarmonicImproper`. Não há restrições geométricas (SHAKE/RATTLE), moléculas rígidas, potenciais Urey–Bradley, Ryckaert–Bellemans, CMAP, ligações reativas ou otimização de múltiplos termos torsionais por tipo.
- **Morse associado à topologia:** `MorseBond` usa parâmetros `r0`, `morse_depth` e `morse_alpha` armazenados por ligação. O potencial não cria nem rompe ligações; a conectividade permanece fixa.
- **Tipos atômicos e campos de força:** `AtomType` e `ForceField` atribuem massa, carga, sigma e epsilon por partícula e calculam mistura LJ. Pares 1–2/1–3 podem ser excluídos e pares 1–4 escalados em LJ, Coulomb direto, Ewald e PME. Ainda não há biblioteca de resíduos, templates, atribuição bonded por tipo, geração automática de parâmetros, leitores ITP/TOP/PRMTOP/PSF ou implementação completa de AMBER/CHARMM/OPLS.
- **Condições periódicas:** as caixas continuam quadradas/cúbicas e usam imagem mínima. Não há suporte geral a caixas ortorrômbicas ou triclinicas. Cada ligação ainda deve permanecer menor que metade do comprimento da caixa para que a reconstrução mínima seja inequívoca.
- **Unidades:** `UnitSystem` converte explicitamente grandezas entre as unidades internas e SI, com convenções de Lennard-Jones e atômicas. O motor continua sem associar automaticamente uma unidade a cada parâmetro; cargas, constante de Coulomb e parâmetros de energia/comprimento devem ser fornecidos em um sistema dimensional coerente.
- **Análise de transporte:** além de MSD/VACF, há estimadores Green–Kubo para viscosidade e condutividade térmica a partir de tensão e corrente de calor fornecidas pelo usuário. O MDkit não calcula automaticamente o tensor de tensão microscópico completo nem a corrente de calor para qualquer combinação de potenciais; difusão coletiva, fatores de estrutura dinâmicos e transporte sob fluxo macroscópico permanecem pendentes. A gravação em fluxo está disponível por arquivos `.npy` mapeados em memória, sem compressão.
- **Comparação e validação:** a comparação entre integradores permanece voltada principalmente a métodos determinísticos. Para métodos estocásticos e NPT são necessárias múltiplas sementes, avaliação de distribuições estacionárias, correlação temporal e análise de incerteza por blocos.

O MDkit continua direcionado principalmente a sistemas simples e de pequeno a médio porte, além de desenvolvimento e validação de algoritmos. PME reduz o custo da soma recíproca explícita, mas requer convergência da malha e ainda não contempla todos os recursos usados em campos de força biomoleculares. As propriedades de transporte Green–Kubo exigem observáveis microscópicos fisicamente consistentes e longas trajetórias; as funções implementadas calculam as integrais, mas não automatizam a geração desses observáveis. A implementação de NPT também não significa que a pressão instantânea seja fixa: pressão e volume flutuam estatisticamente em torno do estado amostrado.

## 8. Roadmap de Desenvolvimento

O desenvolvimento do MDkit será realizado de forma incremental, com a implementação e validação de novos algoritmos e funcionalidades. A versão 1.0.0 corresponde à versão estável descrita neste repositório; as próximas versões 1.x deverão preservar a API pública documentada, salvo correções de comportamento incorreto e mudanças anunciadas conforme a política de compatibilidade.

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

O objetivo de longo prazo é construir uma biblioteca extensível, capaz de incorporar progressivamente novos modelos físicos, algoritmos numéricos e ferramentas de análise.

---

## 9. Licença

Este projeto é distribuído sob a **Licença MIT**, permitindo sua utilização, modificação e distribuição conforme os termos estabelecidos no arquivo [`LICENSE`](LICENSE).

Consulte o arquivo [`LICENSE`](LICENSE) para obter mais informações.

---

**MDkit — Understanding Molecular Dynamics from the Inside (of my ... heart)**
