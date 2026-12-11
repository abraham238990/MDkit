# Changelog

Todas as alterações relevantes do MDkit são documentadas neste arquivo.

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
