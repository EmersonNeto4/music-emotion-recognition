# Preparação da defesa

Respostas curtas às perguntas mais prováveis, por secção. Cada uma diz **onde está a evidência**
(notebook, tabela, figura, PR) para a podermos mostrar. Acrescentar à medida que se decide.

> A defesa é individual e multiplica a nota do projeto. Cada um tem de saber explicar também o
> que os outros fizeram.

---

## Leitura dos dados (infra, PR #24)

**Porque é que o `metadata.csv` é lido todo como texto?**
A inferência de tipos é limpeza implícita: o pandas transformaria sentinelas como `"NA"` ou
`"None"` em `NaN` e esconderia formatos errados antes de os podermos contar. Lendo como texto,
cada conversão (`pd.to_numeric(..., errors="coerce")`) é explícita e conta o que falhou.
- Não apanha números válidos mas impossíveis (`Duration = -1`): isso é das regras de 4.3.
- Custo: cada notebook converte as colunas de que precisa.
- Evidência: `src/ecac/data.py` (docstring de `load_metadata`), decisão #2.

**Porque é que o `read_csv` falhava?**
O ficheiro está alinhado em colunas (`", "` + espaços). O espaço antes das aspas impedia o pandas
de reconhecer as listas de tags entre aspas e partia-as nas vírgulas. Corrigido com
`skipinitialspace=True` + `rstrip` do padding.

---

## 2.3 — Lista de leakage antes da análise

**Como provam que a lista foi feita antes de olhar para os dados?**
Pela data do commit `7429d1c` (2026-10-10), anterior a qualquer notebook. Depois disso o ficheiro
não se edita; a comparação é feita em 3.4.

**Porque é que `Moods`/`MoodsAll` são leakage e não features?**
O rótulo do MERGE foi calculado a partir das tags de humor do AllMusic (mapeadas em
valência/arousal pelas normas de Warriner). Essas colunas não prevêem o alvo: **são o alvo antes
de ser calculado**.

---

## 2.1 / 2.2 — Notebook 01

**Porque é que o exemplo da tabela 2.1 vem só de dev?**
Regra 1: as músicas de teste só se tocam em 14. A 2.1 descreve valores, logo usa só dev.

**Como sabem que as 27 colunas do dicionário são as do ficheiro?**
Um `assert` no notebook compara os dois conjuntos de nomes; se falhasse, o notebook parava.

**Porque é que na 2.2 se contaram ficheiros também das músicas de teste?**
A 2.2 pergunta pelo dataset inteiro, e contar se um ficheiro existe não ajusta nada. Só em dev, os
ficheiros das músicas de teste pareceriam "sem linha". As contagens vêm separadas por partição
(decisão #4).

**Qual é o achado mais importante da 2.2?**
As 281 músicas sem áudio são **todas Q3** (56 % de Q3). A falta depende do alvo: se imputarmos
features de áudio, o kNN aprende "sem áudio ⇒ Q3". Retirá-las faz Q3 passar de classe maior a
minoritária. Evidência: `reports/figures/2.2_cobertura_media.png`.

**Porque é que o caminho dos ficheiros nunca pode ser feature?**
A pasta de cada ficheiro coincide com o `Quadrant` em 100 % dos casos; o `manifest.csv` tem uma
coluna `quadrant`. O caminho **é** o alvo (decisão #5).

**Porque é que o áudio liga por `Audio_Song` e a letra por `Lyric_Song`?**
89 músicas usam IDs internos do MERGE (`A…`/`L…`) com números diferentes entre áudio e letra.
Uma só chave perderia as letras dessas músicas (decisão #3).

**O que são os 893 ficheiros a mais?**
Exatamente as músicas Q2/Q4 retiradas na subamostragem (`IMBALANCE.md`: 673 − 168 = 505,
518 − 130 = 388). Não entram, exceto como media da condição "teto" em 13.

---

## Secção 3 — Notebook 02

**Porque é que se retiraram as 18 linhas repetidas antes da secção 3?**
São cópias exatas. Se ficassem, a mesma música podia cair no treino e no teste de um fold em 3.3 e
fazer parecer preditivas colunas quase únicas (`Title`, IDs). A decisão formal sobre duplicados é
de 4.1.

**Porque é que a 3.3 usa um kNN por coluna e não Cramér's V ou informação mútua?**
- Mesma métrica e mesmo classificador do resto do projeto → números comparáveis.
- Uma medida preditiva não premeia colunas com valores únicos: um ID que só aparece numa música
  não ajuda a prever outra. Com Cramér's V/IM, um ID único teria associação perfeita sem prever nada.
- O vocabulário das tags é ajustado dentro de cada fold (regra 2).

**De onde vêm as linhas de referência 0.14 e 0.25?**
0.14 = macro F1 de responder sempre a classe maioritária. 0.25 = palpite ao acaso com as
proporções das classes (o F1 esperado de cada classe é a sua proporção; a média das proporções de
4 classes é 0.25).

**Como sabem que `Moods` prevê "bem demais"?**
Sozinha dá macro F1 0.83 — tanto quanto o melhor resultado publicado (0.82) com áudio + letra e uma
rede neuronal. Uma coluna de metadados não pode legitimamente fazer isso.

**Porque é que `Artist` prevê bem (0.46) e não é leakage?**
Com CV estratificada, músicas do mesmo artista caem no treino e no teste, e um artista tende a ter
músicas de um mesmo quadrante. É um efeito de grupo, não do alvo; a secção 8 mede-o.

**E a `Relevance` (0.40)?** *(hipótese — a validar)*
Um score de pesquisa não devia prever emoção. As distribuições estão deslocadas por quadrante e
25 dos 33 valores acima de 1.3 são Q1. Hipótese: as músicas foram procuradas por termos de emoção
e o score depende do termo. Não é verificável sem `truth/` (6) ou `merge_original/` (13).

**O que mostra a 3.4?**
6 das 7 colunas informativas (86 %) estavam na lista da 2.3, incluindo as duas "bem demais". A
leitura apanhou todo o leakage verdadeiro e pecou por excesso (9 falsos alarmes) — o lado seguro.

**Quantas músicas de teste partilham artista com dev?**
223 de 409 (54.5 %, com normalização simples). O teste não foi construído por artista; é este
número que decide, em 8.3, que estimativa o teste vai reproduzir.

**Que colunas do metadata ficaram como features?**
8 das 27: `Year`, `LowestYear`, `ActualYear`, `Duration`, `Genres`, `GenreWeights`, `Styles`,
`StyleWeights`. Saem: o leakage (`Moods*`, `num_MoodsAll`), proxies da anotação (`Themes*`,
`Relevance`), administrativas sem informação, colunas quase vazias e identificadores. Evidência:
última célula do notebook 02.

**Porque descartaram colunas que prevêem bem? Não ficam sem features?**
- O `metadata` é uma de quatro fontes, e a menor. O grosso das features vem do áudio, das letras
  e das capas (secção 10: ≥ 10 por domínio). Segundo os autores do MERGE, as letras captam melhor
  a valência e o áudio o arousal.
- `Moods`/`MoodsAll` são a origem do rótulo; mantê-las seria leakage, que 15.3 procura.
- Em deployment (16.4), uma música que ainda não está no catálogo não tem tags de humor, temas
  nem `Relevance` do AllMusic: um modelo que depende delas não funciona na aplicação.
- O enunciado (18): *"A decision that lowered the score and was kept for a good reason is worth
  more than one that raised it and cannot be explained."*

**Porque é que `Genres`/`Styles` ficaram, se também prevêem bem?**
A associação entre género e emoção é legítima (metal vs. baladas) e o género de uma música nova
costuma ser conhecido. Ficam sob vigilância: em 15.3 confirma-se que o modelo não depende só delas.

---

## Visão geral: as quatro fontes e as fases

- **Metadata:** as colunas já existem → perceber, limpar, escolher quais ficam (secções 2–4).
- **Áudio, letras, capas:** não há colunas → criar features em 10 (engenheiradas: nós decidimos o
  que medir; aprendidas: embeddings de modelos pré-treinados), depois reduzir em 11 e comparar em 12.
- Fases: 1–6 perceber e limpar · 7–9 instrumento de medida (kNN + protocolo + baseline) ·
  10–12 features das quatro fontes · 13–16 balanceamento, teste final, interpretação, aplicação.
- O teste só se toca em 14.

---

## Por decidir / validar

- [ ] Hipótese do mecanismo da `Relevance` (3.3).
- [x] ~~Descartar `Themes`/`ThemeWeights` ou manter e verificar em 15.3~~ → descartar (2026-10-10).
- [ ] O que fazer às 281 músicas Q3 sem áudio (4.2 / 4.5).
