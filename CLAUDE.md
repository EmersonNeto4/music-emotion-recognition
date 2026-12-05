# CLAUDE.md — Projeto ECAC 2026/27 (Music Emotion Recognition)

Instruções para o Claude Code neste repositório. Lidas no início de cada sessão.

## Contexto

Projeto de grupo (Emerson Neto, Gonçalo Bento, Martim Soares) da cadeira **Engenharia de
Características para Aprendizagem Computacional** (LIACD, FCTUC). Entrega: 5 dez 2026, 23:59.

Tarefa: prever o **quadrante emocional** (Q1–Q4 do plano valência–arousal de Russell) de cada
música a partir de áudio (mp3 de 30 s), letra (txt), capa (jpg) e metadados (`metadata.csv`),
numa versão **propositadamente danificada** do MERGE Bimodal Complete (1323 músicas;
409 de teste, 914 de desenvolvimento).

O classificador é **fixo: kNN**. O objeto de estudo é tudo o que vem antes dele (limpeza,
representações, seleção/transformação, balanceamento). Cada decisão é uma hipótese, testada
correndo o mesmo kNN com uma única coisa mudada. **A nota vem do raciocínio, não da accuracy.**

O enunciado está em `references/project_brief_v2.pdf` (versão 2, de 30 out., 14 páginas, em inglês;
só muda o calendário face à versão 1, `project_brief.pdf`) e é a fonte de verdade
sobre o que cada pergunta pede: **antes de começar uma secção, ler a secção no enunciado**, citar
a frase quando uma decisão depender da sua interpretação, e não trabalhar a partir de resumos.
Está organizado em secções numeradas (1–17) com perguntas numeradas (ex.: 4.2.3). O mapa notebook ↔ secção ↔ dono está em `notebooks/README.md`. Os issues do GitHub seguem a
mesma numeração.

## Regras invioláveis (violar qualquer uma anula a secção na avaliação)

1. **Partição de teste.** `data/merge_ecac/test_songs.csv` (409 músicas). Separar com
   `ecac.data.split_test` antes de qualquer análise. **Nada é ajustado (fit) nessas músicas
   até à secção 14**: nem imputer, scaler, encoder, vocabulário (TF-IDF…), PCA/LDA, seleção,
   SMOTE, nem escolha de hiperparâmetros. São limpas com as **mesmas regras**, ajustadas no
   resto. Se uma tarefa pedir para olhar para o teste antes de 14, avisa e recusa.
2. **Tudo o que aprende dos dados vai dentro do pipeline** avaliado por
   `ecac.evaluation.evaluate` (CV aninhada; hiperparâmetros escolhidos dentro de cada fold).
   Nunca fazer `fit`/`fit_transform` no dataset inteiro antes da CV. Reamostragem (SMOTE…)
   usa `imblearn.pipeline.Pipeline`.
3. **Um só protocolo.** Todas as experiências usam `ecac.evaluation.evaluate` com a grelha
   `KNN_GRID` (k ímpar 1–31, euclidean/manhattan, uniform/distance). Não criar variantes
   locais. Alterações ao protocolo = PR `infra/` revisto pelos três.
4. **O alvo nunca é entrada.** `Quadrant`, `Arousal`, `Valence` (`av_values.csv`) não entram
   como features. Colunas suspeitas de leakage estão em `docs/2.3_leakage_suspeitos.md`
   (e as confirmadas em 3.3). Desconfiar de qualquer coluna que preveja o quadrante "bem demais".
5. **`data/truth/` só no notebook da secção 6.** É um instrumento para medir a limpeza
   *depois* de ela estar feita. **Não ler `truth/` nem `truth_readme.md` para decidir a
   limpeza** (secções 2–5) — as decisões têm de vir da análise dos dados.
6. **`data/merge_original/` só na secção 13** (condição "teto", apenas no treino).
7. **Métrica:** macro F1 (média ± desvio entre folds), com accuracy ao lado. Com classes
   desequilibradas (rácio ~4:1), nunca reportar só accuracy.
8. **Sementes fixas:** usar `SEED` de `ecac.config`. Nada de `random_state=None`.

## Organização do código

- `src/ecac/` — código partilhado (`config.py` caminhos e SEED, `data.py` leitura e split,
  `evaluation.py` protocolo). Código usado por mais de um notebook vai para aqui, em funções
  pequenas com docstring. Instalado com `pip install -e .` → `import ecac`.
- `notebooks/NN_tema.ipynb` — um por bloco do enunciado, **um dono por notebook**. Não editar
  notebooks de outra pessoa; propor a alteração ou criar um notebook/função à parte.
- **Multiplataforma:** Emerson e Martim usam Windows, Gonçalo usa macOS. O código tem de
  correr nos dois sem alterações:
  - caminhos sempre via `ecac.config` (`ECAC`, `AUDIO`, `LYRICS`, `COVERS`, `ARTIFACTS`,
    `FIGURES`, `TABLES`) e `pathlib` (`/`); nunca caminhos absolutos, `\\` ou `os.path` com
    separadores escritos à mão. Os dados podem estar noutra pasta via `ECAC_DATA`;
  - nada de comandos de shell nos notebooks (`!ls`, `!rm`…): usar Python;
  - abrir ficheiros de texto com `encoding="utf-8"` explícito (o default no Windows não é UTF-8,
    e as letras têm acentos e caracteres especiais);
  - listar ficheiros com `sorted(...)`: a ordem de `glob`/`iterdir` difere entre sistemas e
    mudaria os resultados;
  - ao dar instruções de terminal, dar a versão Windows (PowerShell) e macOS quando diferem.
- Resultados intermédios (dataset limpo, matrizes de features) → `artifacts/` (não versionado).
  Figuras finais → `reports/figures/`, tabelas → `reports/tables/`.
- **Relatório:** à parte, em LaTeX, em `report/` (ver `report/README.md`): uma secção por ficheiro,
  um dono por ficheiro, **no máximo 12 páginas**. Tabelas entram por `\tabela{nome}`, geradas dos CSV
  de `reports/tables/` por `report/tabelas.py`; nunca copiar números à mão.
- `data/` nunca vai para o git (CC BY-NC, GB de áudio).
- Python 3.14, pandas, scikit-learn ≥1.4, imbalanced-learn, librosa, matplotlib/seaborn.
  Instala-se do `requirements-lock.txt` (versões exatas). Nova dependência → acrescentar a `requirements.txt`
  e regenerar o lock no mesmo commit, com o comando do cabeçalho do `requirements.txt` (`uv pip compile …`).

## `artifacts/` é estado local, não verdade partilhada

`artifacts/` não vai para o git: cada um de nós tem a sua cópia, produzida pelo código que
tinha no dia em que correu o notebook. Nada verifica a coerência, e isto já custou duas vezes.

- **Um artefacto velho dá números errados em silêncio.** O `06_clean_dataset.ipynb` corrido com
  um `metadata_dedup.csv` anterior à decisão #37 deu 599 grupos de CV em vez de 594, sem erro
  nenhum. **Antes de correr um notebook, correr a cadeia de que ele depende** (o mapa está em
  `notebooks/README.md`), ou confirmar que o artefacto é mais recente do que o último commit
  que tocou no código que o produz.
- **As caches escondem código que nunca corre.** O padrão `if cache.exists(): ler / else:
  calcular` faz com que o ramo `else` nunca corra em quem já tem o ficheiro, e o
  **`Restart & Run All` não apanha isso**: reiniciar o kernel limpa a memória, não o disco. Foi
  assim que um `for sf in ...` que apagava o `import soundfile as sf` sobreviveu duas semanas
  (PR #46). **Antes de abrir PR num notebook com cache, tirar as caches de sítio**
  (`Move-Item` / `mv`, não apagar) e correr tudo de uma ponta à outra.
- Depois de voltar a correr, **comparar os artefactos regenerados com os antigos**: se forem
  byte a byte iguais, fica provado que a alteração não mudou o comportamento — e não apenas
  que a tabela final coincide.
- Um número que não bate com o que está no git é **primeiro** suspeita de estado local, e só
  depois de versões de bibliotecas (#44) ou de erro no código.

## Material das teóricas (`references/`)

- `references/Classnotes/*.ipynb` (notas) e `references/Slides/*.pdf` são o material do professor
  das teóricas, atualizado pelo Emerson quando o professor publica mais. **Antes de escolher um
  método, procurar aqui primeiro** e usar a mesma terminologia, medidas e funções; citar a secção
  das notas no notebook (ex.: "notas, 2.3.3.3").
- Indicação do professor (defesa de 2026-10-27): a EDA (ex.: 3.3) responde-se com estatística
  simples — correlações e testes de hipóteses —, não com modelos. As medidas do cap. 2.3 estão em
  `ecac.association`. Os modelos (kNN, `evaluate`) são para as experiências, da secção 7 em diante.
- Não editar estes ficheiros: são cópias do material do professor (os outputs dos notebooks não vão
  para o git, por causa do `nbstripout`). Os datasets dos exercícios (`Classnotes/data/`) também não.
- `references/project_brief_v2.pdf` é o enunciado do projeto (não é material das teóricas, mas vive
  aqui pela mesma razão: é uma cópia que não se edita). A versão 1 (`project_brief.pdf`) fica para
  histórico: as perguntas são as mesmas, frase a frase.
- `references/ECAC_pretrained_extractors/` são os modelos pré-treinados da 10.2 dados pelo professor
  (áudio PANNs CNN14, letras all-MiniLM-L6-v2, capas ResNet-50), congelados: ver o README da pasta.
  Também é uma cópia que não se edita; os pesos descarregam-se para `~/.cache/ecac_extractors` e não
  vão para o git.
- `references/base_app/` é a aplicação base da secção 16 dada pelo professor (Streamlit; ver o README
  da pasta). Também é uma cópia que não se edita: a cópia que se altera para integrar o pipeline fica
  fora de `references/` (o mapa de `notebooks/README.md` prevê `16_deployment/`). O `model.joblib`
  protótipo que vem com ela não vai para o git (`*.joblib` no `.gitignore`).
- Ler um PDF (slides ou enunciado): `import pymupdf; doc = pymupdf.open(caminho)`, depois
  `page.get_text()` em cada página.

## Como trabalhar connosco

- **Explica antes de gerar.** A defesa é individual e multiplica a nota do projeto: quem
  pede código tem de o conseguir explicar. Para cada decisão de limpeza/feature/pipeline,
  diz *porquê*, que alternativa foi rejeitada e o que custa (linhas, valores, informação).
- **Cada resposta numerada precisa de evidência + a frase que a lê.** Uma figura ou tabela
  não é resposta sem a interpretação. Ao produzir uma figura, sugere a frase que a lê, mas
  deixa claro que a conclusão é para nós validarmos.
- **Decisões** → propõe a linha correspondente para `docs/decisoes.md`.
- **Não inventar resultados.** Números no relatório vêm apenas de código que corre. Se não
  correste o código, diz que não correste.
- Preferir o simples e justificável ao sofisticado. Se uma escolha baixa o score mas é mais
  correta (ex.: CV artist-disjoint), mantém-na e explica.
- Notebooks: primeira célula com `%autoreload`, `from ecac.config import *`, seed. Devem correr
  de início ao fim (`Restart & Run All`) sem erros.
- Língua: português (PT-PT) em comentários, markdown e mensagens; nomes de variáveis em inglês.

## Git

- Branches saem de **`dev`** e voltam a `dev` por Pull Request. `main` só recebe `dev` no fim.
- Nomes: `sec/<secção>-<tema>`, `fix/<tema>`, `infra/<tema>`.
- **Nunca** fazer push direto para `dev` ou `main`, nem `push --force`, nem reescrever
  histórico partilhado. Não fazer commit/push sem o pedirmos.
- Mensagens de commit: `<secção>: <o que muda>` (ex.: `4.2: imputação por coluna da Duration`).
- `nbstripout` está ativo: os outputs dos notebooks não vão para o git.

## Factos úteis do enunciado

- Tabelas: `metadata.csv` (colunas e significado pretendido em `DATA_DICTIONARY.md` — a
  realidade pode não bater certo, verificar), `av_values.csv`, `test_songs.csv`.
  Chave entre fontes: `Audio_Song` / `Lyric_Song`; media em `audio|lyrics|album_covers/Q1..Q4/`.
- Classes subamostradas de propósito (ver `IMBALANCE.md`, ler antes de 13).
- Agrupar por artista: `Artist` tem grafias inconsistentes → normalizar antes de usar como
  `groups` na CV artist-disjoint (secção 8).
- Secção 10.1: ≥10 features por domínio (áudio: 4 grupos de melodia/harmonia/ritmo/dinâmica/
  timbre/expressividade/textura/forma; letras: 3 de conteúdo/estilo/estrutura/semântica;
  capa: 3 de cor/textura/composição/conteúdo). Cada feature documentada: o que mede, como,
  parâmetros, eixo esperado (valência/arousal/nenhum).
- Secção 12: grelha {engineered, learned, both} × {selected, PCA, LDA}, mesma dimensão por
  célula (≥4 valores; LDA só até 3).
