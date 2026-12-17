# Changelog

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
