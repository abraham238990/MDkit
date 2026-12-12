# Changelog

Todas as alterações relevantes do MDkit são documentadas neste arquivo.

## [0.3.0] - 2026-12-09

### Adicionado

- Termostato de Langevin implementado pelo esquema de integração estocástico BAOAB (B-A-O-A-B).
- Suporte a simulações no ensemble canônico (NVT), mantendo o ensemble NVE como comportamento padrão dos integradores determinísticos.
- Classe pública `LangevinBAOAB` e alias `Langevin`.
- Parâmetros configuráveis de temperatura-alvo, coeficiente de atrito positivo e semente aleatória.
- Registro do ensemble, dos graus de liberdade e dos parâmetros do termostato nos metadados de `SimulationResult`.
- Contagem de graus de liberdade compatível com a dinâmica de Langevin sem restrição do momento do centro de massa (`N * dim`).
- Funções `maxwell_boltzmann_velocity_pdf()` e `maxwell_boltzmann_speed_pdf()` para análise de distribuições de velocidades em 2D e 3D.
- Visualização `plot_velocity_component_distribution()` para comparar o histograma de uma componente de velocidade com a distribuição teórica.
- Exemplo `05_langevin_nvt.py`.
- Testes de termalização, distribuição de velocidades, reprodutibilidade, metadados NVT e normalização das funções de Maxwell-Boltzmann.

### Melhorado

- O `SimulationEngine` passou a identificar o ensemble e consultar o integrador para determinar os graus de liberdade usados no cálculo da temperatura.
- A função `temperature()` aceita uma contagem explícita de graus de liberdade, preservando o comportamento padrão das simulações existentes.
- Validação de massas finitas e positivas e de posições, velocidades e tamanho de caixa finitos no `ParticleSystem`.
- Documentação atualizada para descrever NVE e NVT, o termostato de Langevin e os critérios adequados de validação térmica.
- Versão do pacote atualizada para `0.3.0`.

### Compatibilidade

- `VelocityVerlet` permanece como integrador padrão do `SimulationEngine`.
- As simulações NVE e os integradores da versão `0.2.0` continuam disponíveis.
- O formato `.npz` e a API de trajetória permanecem compatíveis; os metadados agora incluem o ensemble e a configuração do integrador.

## [0.2.0] - 2026-12-09

### Adicionado

- Integrador Euler-Cromer (Euler semi-implícito).
- Integrador Verlet de posição, com reconstrução de velocidades em instantes inteiros e histórico de posições não embrulhadas para condições periódicas.
- Integrador Leapfrog, com velocidades internas defasadas em meio passo e velocidades sincronizadas para análise termodinâmica.
- Ferramenta `compare_integrators()` para executar integradores a partir das mesmas condições iniciais.
- Métricas de comparação: desvio relativo da energia, flutuação energética, temperatura média, desvio-padrão da temperatura, módulo máximo do momento linear e tempo de execução.
- Funções de visualização `plot_integrator_energy_error()` e `plot_integrator_comparison()`.
- Exemplo `04_integrator_comparison.py`.

### Melhorado

- Validação do passo temporal e dos argumentos de amostragem do motor de simulação.
- Cálculo de desvio energético com proteção contra divisão por zero.
- Documentação da API, dos algoritmos e da comparação entre métodos.
- Versão do pacote atualizada para `0.2.0`.

### Compatibilidade

- O `VelocityVerlet` permanece como integrador padrão do `SimulationEngine`.
- Os métodos anteriores, o formato de trajetória `.npz` e a API principal da versão `0.1.0` foram preservados.

## [0.1.0]

- Primeira versão funcional do MDkit.
- Sistemas de partículas 2D e 3D com condições periódicas.
- Potencial de Lennard-Jones.
- Integrador Velocity Verlet e simulações NVE.
- Propriedades termodinâmicas, função de distribuição radial e exportação de trajetórias.
