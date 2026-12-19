> Original working README of the course project (Portuguese), kept for reference. The project brief, slides,
> class notes, base app and dataset it mentions are not included in this public version.

# ECAC 2026/27 — Music Emotion Recognition

Projeto de **Engenharia de Características para Aprendizagem Computacional** (LIACD, FCTUC).
Grupo: Emerson Neto · Gonçalo Bento · Martim Soares.

Prever o **quadrante emocional** (Q1–Q4 do plano valência–arousal de Russell) de uma música a
partir do áudio, letra, capa do álbum e metadados, numa versão propositadamente danificada do
dataset MERGE Bimodal Complete. O classificador é fixo (**kNN**): o trabalho é tudo o que vem
antes dele — limpeza, representações, seleção/transformação, balanceamento — testado com
experiências controladas.

**Entrega:** sábado, 5 de dezembro de 2026, 23:59 (Inforestudante).

## Estrutura

```
src/ecac/          código partilhado (config, leitura de dados, protocolo de avaliação)
notebooks/         um notebook por bloco do enunciado (ver notebooks/README.md)
docs/              lista de leakage de 2.3, registo de decisões
reports/           figuras e tabelas finais
data/              dataset local (NÃO versionado)
artifacts/         matrizes de features e modelos intermédios (NÃO versionado)
```

## Começar

Ver [CONTRIBUTING.md](CONTRIBUTING.md) — setup, workflow de git e regras do grupo.

## Regras de ouro do enunciado

1. `test_songs.csv` é separado antes de tudo. **Nada** é ajustado nele até à secção 14.
   Qualquer resultado que viole isto anula a secção.
2. Tudo o que é ajustado aos dados (imputer, scaler, vocabulário, PCA, seleção, SMOTE) é
   ajustado **dentro** de cada fold → `ecac.evaluation.evaluate`.
3. Métrica principal: macro F1 (média ± desvio entre folds), com accuracy ao lado.
4. Cada figura/tabela vem com a frase que a lê. A nota vem do raciocínio, não da accuracy.

## Calendário

| semana | datas | secções |
|---|---|---|
| 1 | 5–11 out | 1, 2, 3 |
| 2 | 12–18 out | 4.1, 4.2, 4.3 |
| 3 | 19–25 out | 4.4, 4.5, 4.6, 5 |
| 4 | 26 out–1 nov | 6, 7, 8 |
| 5 | 2–8 nov | 9, 10.1 |
| 6 | 9–15 nov | 10.2–10.6, 11 |
| 7 | 16–22 nov | 12 |
| 8 | 23–29 nov | 13, 14 |
| 9 | 30 nov–5 dez | 15, 16, 17 |

Mini-testes: 23 out e 20 nov (TP). Checkpoints nas PL (semanas 1/3/5 ou 2/4/6 a partir de 19 out).

Dados: MERGE (Louro et al., 2024), CC BY-NC 4.0 — https://doi.org/10.5281/zenodo.13939205
