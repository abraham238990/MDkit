<p align="center">
  <img src="images/Cabecalho.png" alt="Cabeçalho" width="100%">
</p>

# MDkit — Classical Molecular Dynamics in Python

**Autor:** Abraham Contreras

> **Biblioteca modular em Python para construção, execução e análise de simulações de Dinâmica Molecular clássica.**

---

## Visão Geral do Projeto

O **MDkit** é uma biblioteca científica desenvolvida em Python para implementar os principais fundamentos computacionais da Dinâmica Molecular clássica (*Molecular Dynamics — MD*).

A proposta é construir uma implementação própria e didática dos algoritmos fundamentais de MD, permitindo compreender como um motor de simulação funciona internamente, desde a definição das partículas e dos potenciais de interação até a integração das equações de movimento e a análise das propriedades físicas do sistema.

O projeto não tem como objetivo competir com softwares consolidados, como LAMMPS ou OpenMM, mas oferecer uma implementação menor e testável, voltada especialmente para estudantes, pesquisadores e todos interessados em computação científica.

- **Linguagem:** Python 3.9+
- **Biblioteca numérica:** NumPy.
- **Visualização:** Matplotlib.
- **Testes:** pytest.
- **Modelo de interação:** Potencial de Lennard-Jones.
- **Ensembles implementados:** NVE.
- **Dimensionalidade:** Sistemas bidimensionais (2D) e tridimensionais (3D).
- **Licença:** MIT.

![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green) ![Status](https://img.shields.io/badge/status-alpha%20v0.1.0-orange)

---

## 1. Funcionalidades Implementadas — v0.1.0

A primeira versão do MDkit implementa um conjunto inicial de ferramentas para simulações de fluidos clássicos com potencial de Lennard-Jones.

| Funcionalidade | Descrição |
| --- | --- |
| Sistemas de partículas | Construção de sistemas em 2D e 3D. |
| Potencial de Lennard-Jones | Cálculo de energia potencial e forças entre partículas. |
| Condições periódicas de contorno | Implementação da convenção da imagem mínima (*Minimum Image Convention*). |
| Potencial truncado e deslocado | Aplicação de raio de corte com deslocamento da energia. |
| Integração temporal | Algoritmo *Velocity Verlet*. |
| Ensemble NVE | Simulações com número de partículas, volume e energia constantes. |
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

O exemplo abaixo demonstra como construir um sistema de partículas, configurar o potencial de interação e executar uma simulação utilizando o integrador *Velocity Verlet*.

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

O potencial de Lennard-Jones utiliza um raio de corte de $(2.5\sigma$), enquanto o passo de integração temporal é definido como $(0.004$) unidades reduzidas.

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

A função `energy_drift()` permite avaliar a conservação da energia total durante a simulação. Já a função de distribuição radial $(g(r)$) fornece informações sobre a organização estrutural das partículas.

### Resultado da Simulação

![NVE run](docs/lj_nve.png)

*Exemplo de evolução da energia durante uma simulação no ensemble NVE.*

Para outros exemplos de utilização, consulte a pasta `examples/` do repositório.

---

## 4. Fundamentos Físicos e Algoritmos

### 4.1. Potencial de Lennard-Jones

O potencial de Lennard-Jones descreve a interação entre pares de partículas considerando contribuições atrativas e repulsivas.

Sua expressão matemática é:

$$\
U(r)=4\varepsilon\left[
\left(\frac{\sigma}{r}\right)^{12}
-
\left(\frac{\sigma}{r}\right)^6
\right]
$$

Em que:

- $(U(r)$): energia potencial de interação.
- $(r$): distância entre as partículas.
- $(\varepsilon$): profundidade do poço de potencial.
- $(\sigma$): distância na qual o potencial é nulo.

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

### 4.2. Integração Temporal — Velocity Verlet

A evolução temporal das partículas é calculada pelo algoritmo *Velocity Verlet*, que utiliza as posições, velocidades e acelerações para atualizar o estado do sistema.

As equações implementadas são:

**Atualização das posições:**

$$
\mathbf{r}(t+\Delta t)=
\mathbf{r}(t)+
\mathbf{v}(t)\Delta t+
\frac{1}{2}\mathbf{a}(t)\Delta t^2
$$

**Atualização das velocidades:**

$$
\mathbf{v}(t+\Delta t)=
\mathbf{v}(t)+
\frac{1}{2}
\left[
\mathbf{a}(t)+\mathbf{a}(t+\Delta t)
\right]\Delta t
$$

O método apresenta boa estabilidade numérica e propriedades de conservação adequadas para simulações no ensemble microcanônico (NVE), desde que o passo temporal seja suficientemente pequeno.

### 4.3. Propriedades Termodinâmicas

O MDkit calcula propriedades físicas fundamentais para acompanhar a evolução do sistema.

**Temperatura:**

$$
T=\frac{2K}{N_f k_B}
$$

Em que $(K$) representa a energia cinética total e $(N_f$) o número de graus de liberdade.

Na implementação atual:

$$
N_f=dN-d
$$

Essa expressão considera a remoção do momento linear total durante a inicialização.

**Pressão:**

$$
P=\frac{2K+W}{dV}
$$

Em que o termo virial é definido por:

$$
W=\sum_{i<j}\mathbf{r}_{ij}\cdot\mathbf{F}_{ij}
$$

Sendo $(d$) a dimensionalidade do sistema, $(V$) o volume e $(\mathbf{F}_{ij}$) a força entre as partículas.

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
│       │   └── Integrator interface, VelocityVerlet
│       │
│       ├── properties/
│       │   └── energies, temperature, pressure, momentum
│       │
│       ├── analysis/
│       │   └── radial distribution function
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
| Potencial | Mínimo do potencial em $(r=2^{1/6}\sigma)$. |
| Energia | Condição $(U(\sigma)=0)$ e energia analítica de dois corpos. |
| Forças | Comparação com diferenças finitas centrais da energia. |
| Virial | Comparação com $(-dU/d\ln(\lambda))$ durante escalonamento uniforme da caixa. |
| Terceira Lei de Newton | Força resultante total igual a zero. |
| Condições periódicas | Interações entre partículas através das fronteiras periódicas. |
| Ensemble NVE | Conservação da energia e do momento linear. |
| Reversibilidade | Verificação da reversibilidade temporal. |
| Passo temporal | Redução das flutuações de energia aproximadamente proporcional a $(\Delta t^2)$ quando o passo é reduzido pela metade. |
| Distribuição radial | Comportamento próximo de $(g(r)=1)$ para gás ideal em 2D e 3D. |
| Estrutura de líquidos | Verificação da organização estrutural de um fluido de Lennard-Jones em $(\rho^*=0.8$). |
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

A versão `0.1.0` representa uma implementação inicial dos fundamentos da Dinâmica Molecular clássica.

Algumas limitações ainda precisam ser consideradas:

- **Complexidade computacional:** o cálculo das forças utiliza uma abordagem vetorizada com NumPy, mas apresenta complexidade $(O(N^2))$.
- **Listas de vizinhos:** ainda não foram implementadas estruturas como *Cell Lists* ou *Verlet Lists*.
- **Ensembles:** atualmente, apenas o ensemble NVE está implementado.
- **Potenciais:** a implementação atual contempla o potencial de Lennard-Jones.
- **Sistemas:** o foco está em sistemas simples de partículas, sem ainda contemplar moléculas com ligações químicas e topologias complexas.

Por essas razões, a aplicação atual é mais adequada para sistemas de até aproximadamente mil partículas, dependendo do hardware e dos parâmetros da simulação.

---

## 8. Roadmap de Desenvolvimento

O desenvolvimento do MDkit será realizado de forma incremental, com a implementação e validação de novos algoritmos e funcionalidades.

| Versão | Funcionalidades Planejadas |
| --- | --- |
| **0.1.0** | Sistemas de partículas, potencial de Lennard-Jones, Velocity Verlet, ensemble NVE e análises básicas. |
| **0.2.0** | Outros integradores: Euler-Cromer, Verlet e Leapfrog, além de ferramenta de comparação entre métodos. |
| **0.3.0** | Implementação do termostato de Langevin e simulações no ensemble NVT. |
| **0.4.0** | Deslocamento quadrático médio (MSD), função de autocorrelação de velocidades (VACF) e coeficiente de difusão. |
| **0.5.0** | Potencial harmônico e implementação de partículas ligadas. |
| **0.6.0** | Interações coulombianas e outros potenciais. |
| **1.0.0** | API estável, documentação completa e benchmarks de desempenho. |

O objetivo de longo prazo é construir uma biblioteca extensível, capaz de incorporar progressivamente novos modelos físicos, algoritmos numéricos e ferramentas de análise.

---

## 9. Licença

Este projeto é distribuído sob a licença **MIT**, permitindo sua utilização, modificação e distribuição conforme os termos estabelecidos pela licença.

Consulte o arquivo [`LICENSE`](LICENSE) para obter mais informações.

---

**MDkit — Understanding Molecular Dynamics from the Inside(of my ... heart).**