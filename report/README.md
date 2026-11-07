# Relatório (LaTeX)

Relatório à parte, em LaTeX desde o rascunho (decisão do grupo, 2026-11-07). **Limite do enunciado: 12
páginas**, com a grelha da 12 e a tabela da 14.1. Escrever já no formato final deixa ver o espaço que cada
secção gasta enquanto se escreve, em vez de cortar tudo na última semana.

## Estrutura

- `main.tex` — preâmbulo, título e a ordem das secções. Não se escreve aqui.
- `sections/NN_tema.tex` — uma por secção do enunciado (1–16), **um dono por ficheiro**, como nos notebooks.
  Cada pergunta numerada já tem o seu marcador `\q{N.N}`, com o texto original do enunciado em comentário
  por cima. O cabeçalho de cada ficheiro diz o dono e o orçamento de páginas.
- `tabelas.py` — gera em `reports/tables/*.tex` as tabelas que o relatório inclui.

## Regras

- **Números só de tabelas geradas pelo código.** Uma tabela entra com `\tabela{nome}`, que inclui
  `reports/tables/nome.tex`, gerado de `nome.csv` por `report/tabelas.py` (`ecac.report.csv_to_tex`).
  Números no texto vêm dos notebooks; não se inventam nem se arredondam de memória.
- **Figuras** de `reports/figures/`: `\includegraphics[width=\linewidth]{nome.png}` (o caminho já está
  configurado).
- **Uma figura ou tabela não é resposta sem a frase que a lê.**
- `\todo` marca o que falta escrever e aparece a vermelho no PDF. Antes da entrega, não pode sobrar nenhum.
- Símbolos: escrever `$\pm$`, `$\to$`, `$\rho$`, `$\geq$` em vez dos caracteres Unicode (o pdflatex não os
  aceita no texto). Vírgula decimal, como no resto do projeto.
- O orçamento soma 11,8 páginas; se uma secção precisar de mais, tira-se a outra, combinado no grupo.

## Compilar

Uma vez, instalar uma distribuição de LaTeX:

| | Windows | macOS |
|---|---|---|
| distribuição | [MiKTeX](https://miktex.org) (instalar pacotes em falta automaticamente: *Yes*) | [MacTeX](https://tug.org/mactex/) |
| precisa de Perl para o `latexmk` | [Strawberry Perl](https://strawberryperl.com) | já vem com o sistema |

Depois, sempre que se quiser o PDF (os comandos são os mesmos nos dois sistemas):

```
python report/tabelas.py      # na raiz do repositório: tabelas dos CSV para .tex
cd report
latexmk                       # PDF em report/build/main.pdf
```

`report/build/` não vai para o git. Sem `latexmk`, `pdflatex main.tex` duas vezes, dentro de `report/`,
dá o mesmo PDF (na pasta `report/`).

**No VS Code** (extensão LaTeX Workshop): a extensão não traz compilador, por isso precisa da distribuição
acima instalada. Abrir `report/main.tex` e compilar; o `latexmkrc` desta pasta é usado.

**No Overleaf:** carregar as pastas `report/` e `reports/` (figuras e tabelas) mantendo a estrutura, e marcar
`report/main.tex` como documento principal (Menu → Main document). O relatório inclui figuras e tabelas por
caminhos relativos a `report/` (`../reports/...`); se o Overleaf não as encontrar, é aí que se ajusta. As
tabelas `.tex` têm de ser geradas antes (`python report/tabelas.py`) e carregadas de novo quando mudarem.
Ainda não foi compilado em nenhum dos dois (2026-11-07).
