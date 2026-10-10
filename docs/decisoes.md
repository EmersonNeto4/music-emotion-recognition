# Registo de decisões

Uma linha por decisão, preenchida **no momento** em que é tomada (não no fim).
Alimenta diretamente 4.6.2 ("o que custou cada decisão") e a tabela 14.1.

| # | secção | decisão | alternativa rejeitada | justificação (evidência) | custo (linhas / valores / informação) | autor | data |
|---|---|---|---|---|---|---|---|
| 1 | 1 | Separar `test_songs.csv` antes de tudo | — | Enunciado, secção 1 | 0 | — | — |
| 2 | 2.1 | Ler `metadata.csv` como texto, sem padding, sem inferir tipos nem NA (`load_metadata`, PR #24) | tipos inferidos pelo pandas; texto com padding | O ficheiro está alinhado em colunas (`", "` + espaços); a inferência esconderia sentinelas e formatos errados que 4.3 tem de ver | Um espaço final que fosse defeito não se distingue do padding | Emerson | 2026-10-10 |
| 3 | 2.2 | Ligar áudio e capas por `Audio_Song`, letras por `Lyric_Song` | uma só chave para todas as fontes | 89 músicas usam IDs internos do MERGE (`A…`/`L…`) com números diferentes entre áudio e letra | 0 | Emerson | 2026-10-10 |
| 4 | 2.2 | Contar as ligações entre fontes nas 1323 músicas, separadas por partição | contar só em dev | A 2.2 pergunta pelo dataset inteiro; contar se um ficheiro existe não ajusta nada; só em dev, os ficheiros de teste pareceriam "sem linha" | Lê-se o `Quadrant` das músicas de teste (só contagens) | Emerson | 2026-10-10 |
| 5 | 2.2 | Nenhuma feature derivada do caminho dos ficheiros nem do `manifest.csv` | — | A pasta coincide com o `Quadrant` em 100 % dos ficheiros; o `manifest` tem coluna `quadrant` | 0 | Emerson | 2026-10-10 |
