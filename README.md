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
- **Modelo de interação:** Potencial de Lennard-Jones.
- **Ensembles implementados:** NVE e NVT.
- **Dimensionalidade:** Sistemas bidimensionais (2D) e tridimensionais (3D).
- **Licença:** MIT.

![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green) ![Status](https://img.shields.io/badge/status-alpha%20v0.3.0-orange)

---

## 1. Funcionalidades Implementadas — v0.3.0

A versão 0.3.0 reúne ferramentas para simulações de fluidos clássicos com potencial de Lennard-Jones, amplia as opções de integração temporal e introduz dinâmica estocástica no ensemble canônico (NVT).

| Funcionalidade | Descrição |
| --- | --- |
| Sistemas de partículas | Construção de sistemas em 2D e 3D. |
| Potencial de Lennard-Jones | Cálculo de energia potencial e forças entre partículas. |
| Condições periódicas de contorno | Implementação da convenção da imagem mínima (*Minimum Image Convention*). |
| Potencial truncado e deslocado | Aplicação de raio de corte com deslocamento da energia. |
| Integração temporal | Euler-Cromer, Verlet de posição, Leapfrog, *Velocity Verlet* e Langevin BAOAB. |
| Comparação de integradores | Execução controlada dos métodos a partir das mesmas condições iniciais, com métricas de energia, temperatura, momento linear e tempo de execução. |
| Ensemble NVE | Simulações com número de partículas, volume e energia constantes. |
| Termostato de Langevin | Controle térmico estocástico por meio do esquema de integração BAOAB. |
| Ensemble NVT | Simulações com número de partículas, volume e temperatura-alvo controlados estatisticamente. |
| Distribuição de Maxwell-Boltzmann | Funções de densidade de probabilidade para componentes de velocidade e módulo da velocidade em 2D e 3D. |
| Propriedades físicas | Energia cinética, potencial e total, temperatura, pressão e momento linear. |
| Análise estrutural | Cálculo da função de distribuição radial g(r). |
| Reprodutibilidade | Condições iniciais com sementes aleatórias controladas. |
| Exportação de dados | Armazenamento de trajetórias e metadados em arquivos `.npz`. |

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

---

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
│       │   └── ParticleSystem, periodic boundaries
│       │
│       ├── potentials/
│       │   └── Potential interface, LennardJones
│       │
│       ├── integrators/
│       │   └── Integrator, EulerCromer, Verlet, Leapfrog, VelocityVerlet, LangevinBAOAB
│       │
│       ├── properties/
│       │   └── energies, temperature, pressure, momentum
│       │
│       ├── analysis/
│       │   └── radial distribution, integrator comparison, Maxwell-Boltzmann PDFs
│       │
│       ├── simulation/
│       │   └── SimulationEngine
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
| Potencial | Mínimo do potencial em $r=2^{1/6}\sigma$. |
| Energia | Condição $U(\sigma)=0$ e energia analítica de dois corpos. |
| Forças | Comparação com diferenças finitas centrais da energia. |
| Virial | Comparação com $-dU/d\ln(\lambda)$ durante escalonamento uniforme da caixa. |
| Terceira Lei de Newton | Força resultante total igual a zero. |
| Condições periódicas | Interações entre partículas através das fronteiras periódicas. |
| Ensemble NVE | Conservação da energia e do momento linear. |
| Ensemble NVT | Relaxação da temperatura em direção ao valor-alvo e flutuações térmicas. |
| Langevin BAOAB | Reprodutibilidade para semente fixa e comportamento do termostato. |
| Maxwell-Boltzmann | Normalização das densidades de probabilidade e comparação estatística dos momentos de velocidade. |
| Integradores | Execução e verificação básica dos quatro métodos disponíveis. |
| Comparação | Mesmas condições iniciais para todos os integradores e consistência das métricas retornadas. |
| Reversibilidade | Verificação da reversibilidade temporal. |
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

## 7. Limitações da Versão Atual

A versão `0.3.0` amplia o MDkit com dinâmica de Langevin e simulações no ensemble NVT. Apesar desse avanço, algumas limitações ainda precisam ser consideradas:

- **Complexidade computacional:** o cálculo das forças utiliza operações vetorizadas com NumPy, mas ainda apresenta complexidade $O(N^2)$. O custo de processamento e a memória necessária para as matrizes de distâncias crescem quadraticamente com o número de partículas.
- **Listas de vizinhos:** ainda não foram implementadas estruturas como *Cell Lists* ou *Verlet Lists*. Mesmo com raio de corte, as distâncias entre todos os pares são calculadas antes da seleção das interações.
- **Ensembles disponíveis:** estão implementados NVE e NVT. Ainda não há controle de pressão ou variação dinâmica do volume, portanto o ensemble NPT não está disponível.
- **Termostatos:** o único método de controle térmico implementado é o termostato de Langevin com divisão BAOAB. Outros métodos, como Nosé-Hoover e Berendsen, não estão disponíveis.
- **Comparação estatística:** a ferramenta de comparação entre integradores foi projetada principalmente para métodos determinísticos. A avaliação de métodos estocásticos exige protocolos específicos, múltiplas sementes aleatórias e análise de médias e distribuições em regime estacionário.
- **Modelos de interação:** a implementação contempla o potencial de Lennard-Jones, sem correções de cauda (*tail corrections*) ou deslocamento das forças no raio de corte. Potenciais adicionais, inclusive interações coulombianas, ainda não estão disponíveis.
- **Representação dos sistemas:** o foco permanece em partículas não ligadas em 2D e 3D. Moléculas com ligações químicas, ângulos, diedros, restrições geométricas e topologias complexas ainda não são contempladas.
- **Unidades:** as simulações utilizam unidades reduzidas de Lennard-Jones, com $\varepsilon=\sigma=m=k_B=1$ como convenção de referência. Ainda não existe uma camada geral de conversão para diferentes sistemas de unidades.

Diante dessas limitações, o MDkit continua direcionado a sistemas simples e de pequeno a médio porte. O principal obstáculo para ampliar o número de partículas permanece sendo a avaliação de interações entre todos os pares, e não o algoritmo de integração temporal isoladamente.

A implementação do NVT também não significa que a temperatura seja mantida exatamente constante a cada passo. O termostato controla a distribuição estatística das velocidades, e a temperatura instantânea apresenta flutuações físicas esperadas no ensemble canônico.

---

## 8. Roadmap de Desenvolvimento

O desenvolvimento do MDkit será realizado de forma incremental, com a implementação e validação de novos algoritmos e funcionalidades. A versão 0.3.0 corresponde à versão descrita neste repositório; as versões seguintes representam os próximos objetivos de desenvolvimento.

| Versão | Funcionalidades |
| --- | --- |
| **0.1.0** | Sistemas de partículas, potencial de Lennard-Jones, Velocity Verlet, ensemble NVE e análises básicas. |
| **0.2.0** | Euler-Cromer, Verlet e Leapfrog, além de ferramenta de comparação entre métodos. |
| **0.3.0** | Implementação do termostato de Langevin com BAOAB, simulações no ensemble NVT e validação da distribuição de velocidades de Maxwell-Boltzmann. |
| **0.4.0** | Deslocamento quadrático médio (MSD), função de autocorrelação de velocidades (VACF) e coeficiente de difusão. |
| **0.5.0** | Potencial harmônico e implementação de partículas ligadas. |
| **0.6.0** | Interações coulombianas e outros potenciais. |
| **1.0.0** | API estável, documentação completa e benchmarks de desempenho. |

O objetivo de longo prazo é construir uma biblioteca extensível, capaz de incorporar progressivamente novos modelos físicos, algoritmos numéricos e ferramentas de análise.

---

## 9. Licença

Este projeto é distribuído sob a **Licença MIT**, permitindo sua utilização, modificação e distribuição conforme os termos estabelecidos no arquivo [`LICENSE`](LICENSE).

Consulte o arquivo [`LICENSE`](LICENSE) para obter mais informações.

---

**MDkit — Understanding Molecular Dynamics from the Inside (of my ... heart)**