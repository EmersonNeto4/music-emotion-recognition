# Dados (não versionados)

O dataset **não** vai para o git (licença CC BY-NC 4.0 e vários GB de áudio).
Cada membro coloca a sua cópia local aqui, com esta estrutura:

```
data/
├── merge_ecac/          # tabelas danificadas — TODO o trabalho é feito sobre estas
│   ├── metadata.csv
│   ├── av_values.csv
│   ├── test_songs.csv
│   └── DATA_DICTIONARY.md
├── merge_original/      # tabelas publicadas (só para 13: o "teto")
├── truth/               # registo das modificações (só para 6: avaliar a limpeza)
├── IMBALANCE.md
├── audio/Q1..Q4/        # mp3
├── lyrics/Q1..Q4/       # txt
└── album_covers/Q1..Q4/ # jpg
```

Do zip do enunciado: o conteúdo de `build/MERGE_ECAC/` e de `dataset/` (audio, lyrics,
album_covers) vai tudo para dentro de `data/`.

Se preferirem deixar os dados noutra pasta (ex.: OneDrive), definam a variável de
ambiente `ECAC_DATA` com esse caminho; `src/ecac/config.py` usa-a se existir.

## Verificar a cópia

Uma cópia incompleta não dá erro: muda os resultados em silêncio. Depois de copiar os dados,
correr uma vez (igual em Windows e macOS, com o ambiente ativado):

```bash
python -m ecac.check_data                       # compara com a referência; tudo "OK"?
python -m ecac.check_data --zip <dataset.zip>   # se tiverem o zip: diz que ficheiros faltam ou diferem
```

Se alguma pasta sair `DIFERENTE`, voltar a copiá-la do zip.

## Regras
- `truth/` só é aberto no notebook da secção 6. Nunca é usado para decidir a limpeza.
- `merge_original/` só é usado em 13 (condição "teto") e nunca na partição de teste.
