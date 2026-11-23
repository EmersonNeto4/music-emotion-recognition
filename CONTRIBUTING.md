# Workflow do grupo

Emerson Neto · Gonçalo Bento · Martim Soares

## Ideia geral: `main` ← `dev` ← branches de trabalho

```
main ──●─────────────────────────────────────────────●──▶  entrega final (5 dez)
        \                                           /
dev      ●────────●──────────●────────●──────────●──▶   integração do dia a dia
          \      /  \       /  \     /
           ●──●──●     ●──●──●    ●──●
       sec/4.2-missing  sec/10a-audio  fix/...
```

- **`main`**: versão entregue. Só recebe um merge de `dev`, no fim do projeto.
- **`dev`**: onde o trabalho de todos se junta. É o branch por omissão do repositório,
  por isso os Pull Requests abrem automaticamente contra `dev`.
- **branches de trabalho**: saem sempre de `dev` e voltam para `dev` por Pull Request.

1. **Tudo começa num issue.** Um issue por subsecção do enunciado (já criados, com milestone
   da semana). Atribui-te o issue antes de começar.
2. **Um branch por issue**, a partir de `dev` atualizado:
   ```bash
   git switch dev && git pull
   git switch -c sec/4.2-missing
   ```
   Nomes: `sec/<secção>-<tema>` para trabalho do enunciado, `fix/<tema>` para correções,
   `infra/<tema>` para coisas de `src/` partilhadas.
3. **Commits pequenos e frequentes**, mensagem no imperativo com o nº da secção:
   `4.2: classificar mecanismo de missingness da Duration`.
4. **Push e Pull Request para `dev` cedo** (pode ser *Draft*). Escreve `Closes #12` na descrição
   (tem de ser em inglês: o GitHub só fecha o issue sozinho com `Closes`, `Fixes` ou `Resolves`;
   `Fecha #12` não liga o PR ao issue). Se o PR só faz parte do issue, escreve `Parte de #12`.
5. **Revisão por 1 colega** antes do merge. O revisor confirma a checklist do template,
   sobretudo: *nada foi ajustado no teste* e *o notebook corre do início ao fim*.
6. **Squash and merge** para `dev`, apaga o branch. `dev` fica com 1 commit por tarefa.
7. **No fim** (semana 9): PR de `dev` para `main`, revisto pelos três depois de correr tudo
   do início ao fim num ambiente limpo. É esse estado de `main` que se entrega.

Ninguém faz push direto para `dev` nem para `main`.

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
corrompe a pasta `.git`. Usem, por exemplo, `C:\dev\ecac-mer` (Windows) ou `~/dev/ecac-mer`
(macOS; atenção ao iCloud em Documentos/Secretária). Os dados podem ficar no OneDrive/iCloud e
apontar com a variável `ECAC_DATA`.

**Um só protocolo de avaliação.** Todas as experiências usam
`ecac.evaluation.evaluate(...)`. Mudar o protocolo = PR `infra/` revisto pelos três.

**Sementes fixas.** `SEED` em `src/ecac/config.py`. Nada de `random_state=None`.

**Decisões.** Cada decisão de limpeza/pipeline → uma linha em `docs/decisoes.md` no próprio PR.

## Ritmo semanal

| quando | o quê |
|---|---|
| início da semana (15 min) | ver o milestone da semana, distribuir issues |
| durante | branch → commits → PR draft |
| até 2 dias antes do checkpoint | PRs da semana revistos e em `dev` |
| antes de cada checkpoint | cada um explica aos outros o que fez (a defesa é **individual** e multiplica a nota do projeto) |

## Setup (uma vez)

```bash
git clone https://github.com/EmersonNeto4/ecac-mer.git   # numa pasta fora do OneDrive/iCloud
cd ecac-mer
git switch dev                    # trabalha-se sempre a partir de dev
python -m venv .venv               # Python 3.14 (o lock só serve nesta versão); macOS: python3 -m venv .venv
.venv\Scripts\activate            # Windows (PowerShell)
# source .venv/bin/activate        # macOS
pip install -r requirements-lock.txt   # versões exatas: todos com o mesmo ambiente (decisão 44)
pip install -e .                  # torna "import ecac" disponível nos notebooks
nbstripout --install
# copiar o dataset para data/ (ver data/README.md) ou definir ECAC_DATA
python -m ecac.check_data        # confirma que a cópia dos dados está completa
```

## Comandos do dia a dia

```bash
git switch dev && git pull                  # atualizar
git switch -c sec/4.4-outliers              # novo trabalho
git add -p && git commit -m "4.4: ..."      # gravar
git push -u origin sec/4.4-outliers         # publicar → abrir PR no GitHub
git switch dev && git pull                  # depois do merge
git branch -d sec/4.4-outliers
```

Se o teu branch ficou para trás de `dev`: `git switch o-teu-branch && git merge dev`.
