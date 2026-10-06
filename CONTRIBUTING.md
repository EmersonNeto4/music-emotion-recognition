# Workflow do grupo

Emerson Neto · Gonçalo Bento · Martim Soares

## Ideia geral (GitHub Flow simplificado)

```
main ──●──────────●──────────●────────●──▶   (sempre corre; protegido)
        \        /  \       /
         ●──●──●     ●──●──●
     sec/4.2-missing   sec/10a-audio
```

1. **Tudo começa num issue.** Um issue por subsecção do enunciado (já criados, com milestone
   da semana). Atribui-te o issue antes de começar.
2. **Um branch por issue**, a partir de `main` atualizado:
   ```bash
   git switch main && git pull
   git switch -c sec/4.2-missing
   ```
   Nomes: `sec/<secção>-<tema>` para trabalho do enunciado, `fix/<tema>` para correções,
   `infra/<tema>` para coisas de `src/` partilhadas.
3. **Commits pequenos e frequentes**, mensagem no imperativo com o nº da secção:
   `4.2: classificar mecanismo de missingness da Duration`.
4. **Push e Pull Request cedo** (pode ser *Draft*). Escreve `Fecha #12` na descrição.
5. **Revisão por 1 colega** antes do merge. O revisor confirma a checklist do template,
   sobretudo: *nada foi ajustado no teste* e *o notebook corre do início ao fim*.
6. **Squash and merge** para `main`, apaga o branch. `main` fica com 1 commit por tarefa.

Ninguém faz push direto para `main`.

## Regras que evitam dores de cabeça

**Notebooks e git.** Os `.ipynb` dão conflitos horríveis. Por isso:
- *um dono por notebook* (ver `notebooks/README.md`);
- `nbstripout` instalado em todos os clones (remove outputs no commit → diffs limpos):
  ```bash
  pip install nbstripout && nbstripout --install
  ```
- código partilhado vive em `src/ecac/` (ficheiros `.py`, que fazem merge bem).

Se a entrega final for "notebook como relatório", os outputs são gerados no fim com
`jupyter nbconvert --execute --to notebook` — não precisam de estar no git.

**Dados.** Nunca no git (ver `data/README.md`). Cada um tem a sua cópia local.

**OneDrive.** Não clonem o repositório para dentro do OneDrive/Dropbox: a sincronização
corrompe a pasta `.git`. Usem, por exemplo, `C:\dev\ecac-mer`. Os dados podem ficar no
OneDrive e apontar com a variável `ECAC_DATA`.

**Um só protocolo de avaliação.** Todas as experiências usam
`ecac.evaluation.evaluate(...)`. Mudar o protocolo = PR `infra/` revisto pelos três.

**Sementes fixas.** `SEED` em `src/ecac/config.py`. Nada de `random_state=None`.

**Decisões.** Cada decisão de limpeza/pipeline → uma linha em `docs/decisoes.md` no próprio PR.

## Ritmo semanal

| quando | o quê |
|---|---|
| início da semana (15 min) | ver o milestone da semana, distribuir issues |
| durante | branch → commits → PR draft |
| até 2 dias antes do checkpoint | PRs da semana revistos e em `main` |
| antes de cada checkpoint | cada um explica aos outros o que fez (a defesa é **individual** e multiplica a nota do projeto) |

## Setup (uma vez)

```bash
git clone https://github.com/EmersonNeto4/ecac-mer.git C:\dev\ecac-mer
cd ecac-mer
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
pip install -e .                  # torna "import ecac" disponível nos notebooks
nbstripout --install
# copiar o dataset para data/ (ver data/README.md) ou definir ECAC_DATA
```

## Comandos do dia a dia

```bash
git switch main && git pull                 # atualizar
git switch -c sec/4.4-outliers              # novo trabalho
git add -p && git commit -m "4.4: ..."      # gravar
git push -u origin sec/4.4-outliers         # publicar → abrir PR no GitHub
git switch main && git pull                 # depois do merge
git branch -d sec/4.4-outliers
```

Se o teu branch ficou para trás de `main`: `git switch o-teu-branch && git merge main`.
