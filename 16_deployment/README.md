# Secção 16 — a aplicação com o pipeline final integrado

Esta pasta é a **nossa cópia alterada** da aplicação base que o professor deu. A original, tal como foi
entregue, está em `references/base_app/` e não se edita — serve de prova do que mudámos (é o que a 16.2
do relatório responde).

O que a aplicação faz: recebe os metadados de uma música, um mp3, um ficheiro de letra e uma imagem de
capa, e prevê o **quadrante emocional** (Q1–Q4 do plano valência–arousal de Russell) com a sua
probabilidade. O modelo é o pipeline final da secção 14 (decisão 67): engenheiradas → LDA a 3 → kNN
com k = 21.

## Instalar

**Um só ambiente, o do projeto** — não um ambiente próprio da aplicação. A 16.3 compara as previsões
desta aplicação com as do notebook 14, e isso só é uma comparação se as duas correrem com as mesmas
versões: o README original avisa que outro scikit-learn muda uma previsão. O `streamlit==1.67.0` está
no `requirements.txt` e no `requirements-lock.txt` do projeto (proposta do Emerson na revisão do #90).

Da raiz do repositório, **Python 3.14** (o `pyproject.toml` exige `>=3.14,<3.15`):

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-lock.txt
pip install -e .
```

**macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e .
```

O `pip install -e .` **não é opcional:** o `model.joblib` guarda as nossas classes pelo caminho de
import (`ecac.imputation.MetadataImputer`, `ecac.tags.TagEncoder`), por isso sem o `ecac` instalado o
`joblib.load` falha.

**Os dados** vêm de onde o resto do projeto os lê (`ecac.config`): `data/` na raiz do repositório, ou
a pasta que a variável `ECAC_DATA` indicar. Não é preciso a árvore `dataset/build/MERGE_ECAC/...` que a
aplicação original esperava — foi a primeira coisa que mudámos, e é também o que a faz correr em
Windows e macOS sem alterações.

## Antes de tudo: `artifacts/` não está no git

Esta é a parte que um clone limpo não tem, e sem ela **nada nesta pasta corre**. O `artifacts/` é
estado local (ver `CLAUDE.md`), não é versionado, e a aplicação precisa dele por dois caminhos:

| o quê | quem o escreve | para quê |
|---|---|---|
| `artifacts/` (dataset limpo) | `notebooks/06_clean_dataset.ipynb` | tudo |
| `artifacts/features/*_engineered.csv` | `notebooks/10a_features_audio.ipynb`, `10b`, `10c` | o reajuste do `train()` e as features por música |
| `artifacts/14_modelo_final.joblib` | `notebooks/14_final_test.ipynb` | o modelo que o `train()` copia |
| `artifacts/14_previsoes_teste.csv` | `notebooks/14_final_test.ipynb` | a demonstração da 16.3 |

Com o dataset em `data/` (ou `ECAC_DATA`) e o ambiente instalado, confirmar e correr por esta ordem:

```bash
python -m ecac.check_data
jupyter nbconvert --execute --to notebook --inplace notebooks/06_clean_dataset.ipynb
jupyter nbconvert --execute --to notebook --inplace notebooks/10a_features_audio.ipynb
jupyter nbconvert --execute --to notebook --inplace notebooks/10b_features_lyrics.ipynb
jupyter nbconvert --execute --to notebook --inplace notebooks/10c_features_cover.ipynb
jupyter nbconvert --execute --to notebook --inplace notebooks/14_final_test.ipynb
```

O 10a e o 14 são os demorados (a extração do áudio e a CV aninhada). Sem o 14, o `train()` ainda
reajusta a partir das nossas 896 músicas limpas — mas **a 16.3 não se pode demonstrar**, porque não há
previsões do notebook com que comparar.

## Escrever o modelo

```bash
python student_pipeline.py
```

Escreve `model.joblib` (não vai para o git: `*.joblib` está no `.gitignore`) e imprime o caminho.
Faz uma de duas coisas:

1. **se existir `artifacts/14_modelo_final.joblib`**, copia-o. É o estimador que o notebook 14 ajustou
   nas 896 músicas de dev. É este o caminho que a 16.3 usa, porque a pergunta pede *"the same fitted
   parameters"* — com o ficheiro isso é verdade por construção;
2. **se não existir**, reajusta a partir das nossas 896 músicas limpas com os hiperparâmetros da 14.2.
   Dá o mesmo modelo no ambiente do `requirements-lock.txt`. **Mas este caminho também precisa do
   `artifacts/`**: o reajuste lê as matrizes da 10.1 em `artifacts/features/`. Não é uma saída para
   quem não correu os notebooks — é uma saída para quem tem o `artifacts/` mas apagou o `joblib`.

Correr sempre `python student_pipeline.py`, e não chamar `train()` à mão: de outra forma as classes
ficam gravadas como `__main__.X` e a página não as consegue abrir.

## Correr a página

```bash
streamlit run app.py --server.address 127.0.0.1
```

Abre em `http://localhost:8501`. O `--server.address 127.0.0.1` limita-a a esta máquina; sem ele o
Streamlit escuta em todos os interfaces.

Como usar: escolher uma música no menu **Observation** (as caixas preenchem-se), **carregar os três
ficheiros** nos uploaders, e carregar em **Predict**. Sem os ficheiros a previsão corre igual, a partir
dos metadados — e pode dar outro resultado, porque o imputer enche o que falta com as medianas do
treino (decisão 73). Isso é comportamento esperado, não avaria.

Atenção à chave das letras: o ficheiro da letra é a `Lyric_Song`, que é **diferente** da `Audio_Song`.
Para a música `A005` a letra é `L055.txt`.

## Reproduzir a 16.3

```bash
python demo_16_3.py
```

Escreve `reports/tables/16.3_dez_musicas.csv`: dez músicas do teste pela aplicação, com a previsão e a
confiança do notebook ao lado, mais quantas das 80 colunas de entrada coincidem. Dá **10/10 previsões
idênticas e 800/800 colunas iguais**.

As dez saem de uma regra fixada antes de ver resultados — ordenadas por `Audio_Song`, as duas primeiras
de cada quadrante mais as duas primeiras sem capa — e incluem **dois erros do modelo**, de propósito:
reproduzir os erros prova mais do que reproduzir os acertos.

Para verificar o mesmo pela **interface**, com os ficheiros a passar pelos uploaders, da raiz do
repositório:

```bash
python tests/test_16_3_pagina.py
```

## O que mudámos face ao protótipo

A resposta completa é a 16.2 do relatório; em resumo, e tudo em `student_pipeline.py` e `contract.py`:

| | |
|---|---|
| caminhos | de `dataset/build/MERGE_ECAC/...` para `ecac.config` |
| features | calculadas **por música e por caminho** em `ecac.serving`, com os mesmos 80 nomes de coluna da matriz de treino — a aplicação liga-as ao modelo **pelo nome**, logo um nome trocado não dá erro: dá outra previsão |
| letras | o `feature_row` passa o `Title`, sem o qual a `title_mentions` fica a 0 em todas as músicas |
| áudio | lido por caminho a 22 050 Hz mono (decisão 48) |
| metadados | as 8 colunas da decisão 9, repostas antes do imputer (uma célula vazia chega como **chave ausente**, não `""`), e escolhidas por lista do que **entra** — senão o menu traz as colunas de fuga que a decisão 9 tirou |
| formulário | `METADATA_FIELDS` passa de 4 para 8 campos |
| modelo | o estimador do notebook 14, em vez de um ajuste nas linhas cruas |
| página | passou a dizer o que é cada quadrante: `Q1` sozinho não é uma resposta para quem a usa |

## Se alguma coisa falhar

- **`No stored model at .../model.joblib`** → correr `python student_pipeline.py`.
- **`A linha de features não bate com as colunas do modelo`** → o `ecac.serving` e o `model.joblib`
  divergiram; voltar a correr `python student_pipeline.py`. A mensagem diz **quais** colunas faltam ou
  sobram.
- **A previsão não bate com a do notebook** → olhar primeiro para o painel **Absent** da página. Se
  listar `audio file`, `lyrics file` ou `cover image`, é porque algum ficheiro não foi carregado, e a
  previsão foi feita só com os metadados.
- **`ModuleNotFoundError: ecac`** → falta o `-e ..`; reinstalar do `requirements.txt`.
