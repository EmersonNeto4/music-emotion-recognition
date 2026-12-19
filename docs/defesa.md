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

**Porque é que no início liam o CSV com `skipinitialspace` + `rstrip`, e porque deixaram?**
A nossa cópia local do `metadata.csv` tinha sido reescrita com as colunas alinhadas por espaços
(12,9 MB; o original tem 1,2 MB). Escrevemos o leitor para esse formato. O `ecac.check_data` mostrou
que a cópia não era a do enunciado; com o original, um `read_csv` simples chega. Tirar o `strip`
importa: apagava 44 defeitos reais (espaços a mais nas pontas em 24 `Artist` e 20 `Title`), que são
precisamente o que 4.1.5 e 4.3 têm de encontrar. Evidência: decisão #23.
- Lição (a mesma de #22): verificar a cópia dos dados antes de interpretar o que se vê.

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
O caminho de cada ficheiro **é** o alvo (pasta = `Quadrant` em 100 % dos casos), e a tabela tem 25
IDs repetidos. Áudio e letras estão completos (1323 de 1323); só faltam 109 capas, 7–10 % de cada
quadrante, sem relação aparente com o alvo. Evidência: `reports/figures/2.2_cobertura_media.png`.

**Não tinham concluído que faltava áudio em Q3?**
Sim, e estava errado. Numa primeira versão contámos 281 músicas Q3 sem mp3 e lemos isso como uma
falta que depende do alvo. A causa era uma **cópia local incompleta** da pasta `audio/Q3`: o
enunciado diz que a media não foi alterada e a cópia do Gonçalo tinha os 500 ficheiros. Com a pasta
reposta, os notebooks foram corridos de novo: as 1323 músicas têm áudio, e os 281 ficheiros repostos
abrem todos e duram ~30 s como os outros. O 4.1 não mudou (decisão #22).
- Lição: uma falta perfeitamente alinhada com uma classe é suspeita *nos dois sentidos*. Pode ser
  um defeito do dataset, mas também do nosso processo. Antes de interpretar, confirmar que a cópia
  local está inteira.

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
São cópias exatas. Os testes da 3.3 supõem observações independentes (notas, 2.3.2.2); uma música
contada duas vezes inflacionaria o χ² e o H sem trazer informação. A decisão formal sobre
duplicados é de 4.1.

**Como mediram a 3.3? Não treinaram um modelo?** *(refeita em 2026-10-27, decisão #30)*
Não: é exploração, com a estatística simples do cap. 2.3 das notas, nas 914 músicas de dev. Primeiro
tínhamos usado um kNN por coluna; o professor disse na defesa que a 3.3 é para correlações e testes
de hipóteses, e refizemo-la. Medida conforme o tipo (`ecac.association`):
- numérica × quadrante: **Kruskal–Wallis** H e **ε²** (por ranks, porque os valores em bruto têm
  sentinelas e escalas misturadas); mais o **Spearman ρ** com a valência e o arousal;
- categórica × quadrante: **χ²** e **V de Cramér corrigido** (Bergsma);
- listas de tags: um **χ² por tag** (presença × quadrante), tags em ≥ 20 músicas, **Holm a 1 %**.

**Porquê o V corrigido?**
Uma coluna com um valor por música (um ID) dá V = 1 e Theil's U = 1 sem correção — cada música é o
seu nível. Com a correção de Bergsma dá 0. Foi isso que verificámos com o `Audio_Song` (notas, 2.3.3.3).

**Porque é que não chega o p-value?**
Com 914 músicas quase tudo é significativo (*"with a large enough sample every table is
significant"*). Por isso "informativa" = significativa (Holm a 1 %) **e** efeito ≥ 0,1, o limiar de
"fraca" das notas. Exemplo: os anos têm p < 0,01 mas efeito ≈ 0,14 — fraco.

**Como sabem que `Moods`/`MoodsAll` estão "bem demais"?**
124 das 131 tags de `MoodsAll` e 107 das 117 de `Moods` estão associadas ao quadrante, com V até
0,77 (*Aggressive* → Q2) e as tags a cair no quadrante que o nome diz (*Sad* → Q3, *Calm/Peaceful* → Q4).
Regra das notas (2.3.2): *"A variable that is far more associated with the target than everything
else is, until proven otherwise, a leak."* E o mecanismo é conhecido: o rótulo foi calculado destas tags.

**Porque é que `Artist` aparece forte (V corrigido 0,45) e não é leakage?**
Com 655 artistas para 914 músicas todas as células esperadas ficam abaixo de 5: o χ² não é fiável e
não declaramos significância. O que se vê é o efeito de grupo (um artista tende a ficar num quadrante),
não o alvo; a secção 8 trata-o com a CV artist-disjoint.

**E a `Relevance`?** *(hipótese — a validar)*
É a numérica mais associada (√ε² = 0,56; a seguinte fica em 0,28) e tem **ρ = 0,54 com a valência**.
Um score de pesquisa não devia medir emoção. Hipótese: as músicas foram procuradas por termos de
emoção e o score depende do termo. Não é verificável sem `truth/` (6) ou `merge_original/` (13).

**Apareceu alguma associação inesperada?**
O nº de edições/álbuns (`Appearances*`, ≈ 0,26): as músicas de valência positiva aparecem em mais
álbuns (mediana 4 em Q1 contra 1 em Q2). É popularidade e compilações, não o alvo; mas é informação de
catálogo que uma música nova não tem (16.4), por isso não entra como feature.

**O que mostra a 3.4?**
10 colunas informativas, 6 delas (60 %) na lista da 2.3 — e as **quatro associações fortes**
(`MoodsAll`, `Relevance`, `Moods`, `Themes`) estavam todas lá. As 4 não listadas são associações
legítimas (anos, popularidade) que a documentação não deixava adivinhar; a 2.3 procurava por onde o
alvo podia entrar, não sinal. A leitura apanhou o leakage todo e pecou por excesso (9 listadas sem
associação) — o lado seguro.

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

## 4.1 — Duplicados (notebook 03)

**Como distinguem uma linha repetida, uma gravação repetida e uma canção repetida?**
Três níveis, com evidência diferente. *Linha*: todas as colunas iguais (25). *Gravação*: o mp3 tem
os mesmos bytes (MD5), mesmo com IDs diferentes. *Canção*: a letra é a mesma (Jaccard de
shingles de 3 palavras), mesmo que a gravação seja outra (remaster, edit, cover). Evidência:
`src/ecac/duplicates.py`, decisões #10–#12.

**As quatro evidências concordam? Qual estabelece "mesma gravação"?**
Não concordam, e cada uma serve para uma coisa. O **MD5 do áudio** estabelece a mesma gravação; a
**letra** estabelece a mesma canção. O ID não chega (o mesmo ficheiro aparece como `A…` e `MT…`;
o `AllMusic Id` só repete o sentinela `not_found`) e artista+título falha com `- Remastered` ou
censura (`F******`).

**Porque não usaram a semelhança de áudio?**
Dos 174 pares com cos ≥ 0,90, só 4 são pares firmes; 170 não têm letra parecida nem MD5 igual. Dos
100 desses inteiramente em dev (com `Genres` nas duas músicas), 97 partilham género, contra 39 % de
todos os pares de dev. As características (chroma, MFCC) captam o tipo de música, não a identidade
da gravação. Evidência: notebook 03, célula a seguir à pista de áudio.

**Um remix ou uma versão ao vivo é duplicado?**
Não é duplicado de gravação: o áudio é outro. Mas é a mesma canção e, em dev, as versões partilham
quadrante (15 de 15), por isso são vizinhos "cábula". Mantém-se e fica **no mesmo grupo** da CV. Apagar perderia dados; o problema é de
avaliação (o vizinho "cábula" entre treino e validação) e resolve-se no protocolo.

**Há músicas dos dois lados da fronteira do teste? O que faz ao score?**
19 pares (1 gravação, 18 canções). Saem 17 músicas de dev (decisão #14; falta a revisão do grupo no PR). O vizinho mais próximo de uma música
de teste no treino é a sua própria versão, com o mesmo quadrante: o score de teste sai inflacionado.
Sem mexer na partição, retira-se do **dev** a música que tem versão no teste. O efeito no score
mede-se em 14 (pontuar o teste com e sem estas músicas).

**Porque o grupo da CV é artista ∪ canção e não só artista?**
Há covers com artistas diferentes (Isley Brothers/Beatles, *Twist and Shout*): agrupar por artista
não os separa: em dev, com A, 10 dos 14 pares de canção/gravação podem cair em folds diferentes;
com B, nenhum. B é superconjunto de A, logo continua artist-disjoint como pede o enunciado.
Custo: o maior grupo passa de 17 a 24 músicas e os folds ficam tão equilibrados como com A
(179–180 músicas; desvio máximo de classe 0,005, A: 0,004). Evidência: decisão #16.

**Comparar dev com teste para achar gémeos não viola a regra do teste?**
Só se **detetam pares** (MD5, letra, artista+título): nada é ajustado e o `Quadrant` não entra. A
única padronização (da pista de áudio) usa média e desvio de dev. O que se faz com o resultado
(retirar do dev, #14) está registado e é validado pelo grupo. Para dizer algo sobre quadrantes de
pares só se usaram pares inteiramente em dev.

**Qual é o ponto fraco dos limiares?**
São meus, escolhidos a olhar para a lista de pares, e não estão calibrados com verdade (não há
conjunto de duplicados conhecidos: as 25 linhas repetidas partilham o mesmo ficheiro, a distância
é trivialmente 0). Em 6 só se pode medir se `truth/` marcar duplicados.

---

## 4.2 — Valores em falta (notebook 04)

**O que conta como "em falta"?**
Célula vazia **ou sentinela**: um código que quer dizer "desconhecido" (`Duration` 0, −1, 9999;
`ActualYear` 0, 9999; `AllMusic Id` `not_found`). Reconhece-se por ser um valor exato repetido muito
mais do que os vizinhos e fora do domínio da coluna: a `Duration` 0 aparece 59 vezes, a duração real
mais comum (183 s) 10. Sem as sentinelas, a falta da `Duration` seria 20 % em vez de 30 %.
Evidência: `ecac.cleaning.SENTINELS`, decisão #18.

**Qual é a diferença entre uma sentinela e um erro de 4.3?**
A sentinela não é um valor, é a ausência dele escrita como número. Uma `Duration` de 3,5 (minutos) ou de
205 000 (milissegundos), ou um `ActualYear` 2034, são valores verdadeiros mal escritos ou impossíveis:
ficam para 4.3, onde se decide se se reparam.

**Como classificaram o mecanismo sem olhar para o nome da coluna?**
Testando de que é que a falta depende, só em dev: da recolha (`Old`/`New`), do ano, da falta das outras
colunas e do quadrante (só para descrever; nada é ajustado). A recolha `New` explica um bloco inteiro
(metade das colunas falta a 100 %); um segundo bloco de 42 músicas não tem nenhuma data. Evidência:
`reports/figures/4.2_mapa_falta.png`, `reports/tables/4.2_mecanismos.csv`.

**Se a falta depende do quadrante, e o quadrante é observado no treino, não é MAR?**
Em rigor, condicionando no quadrante seria MAR. Mas o quadrante é o alvo: não existe no teste nem na
aplicação, e não pode ser usado para imputar. Para o pipeline, essa falta é não ignorável; chamámos-lhe
"MNAR provável" (`Genres`, `Themes`, parte do `LowestYear`).

**A falta da `Duration` depende do quadrante (37 % em Q4, 18 % em Q2). Porque é MAR pelo ano?**
Porque Q4 é o quadrante mais antigo (mediana 1989,5) e as músicas antigas têm menos duração registada.
Numa regressão logística com ano e quadrante, o quadrante deixa de contar (p 0,58) quando o ano entra.

**Porque é que o método de imputação muda entre colunas?**
A pergunta que decide não é o mecanismo, é "há uma coluna observada que saiba o valor que falta?".
- Datas: sim, a irmã (`Year` = `ActualYear` em 92 %) → regra, sem aprender nada; mediana só para as 70
  músicas sem nenhuma data.
- `Genres`: sim, os `Styles` → mapa estilo → género, 94 % de acerto em artistas não vistos (moda: 51 %).
- `Duration`: não (o ano quase não a prevê, Spearman 0,19) → mediana; a da década mudaria só −5 s.
Evidência: decisões #19–#21, `ecac.imputation.MetadataImputer`.

**Onde é ajustado o imputer?**
Dentro do pipeline avaliado por `evaluate`, em cada fold (regra 2). As medianas e o mapa estilo → género
são aprendidos no `fit`; as regras (sentinelas, datas entre irmãs) não aprendem nada e aplicam-se igual ao
teste.

**4.2.3 — Qual é a imputação tentadora e errada?**
A `Duration` pela mediana de cada quadrante: parece respeitar o mecanismo (a falta "depende" do quadrante).
Num kNN só com a `Duration`, faz o macro F1 passar de 0,25 (adivinhar com as proporções dá 0,23) para 0,53 sem a coluna ganhar
informação: as 270 músicas em falta recebem um de quatro valores exatos e o kNN lê neles o rótulo. Usa o
alvo, a dependência era do ano, e o ganho vem do valor imputado. A outra tentação, ler a duração do mp3,
daria ~30 s a todas (são excertos). Evidência: `reports/tables/4.2.3_duration_imputacao.csv`.

**O professor disse que a 3.3 devia ser estatística, não modelação. Porque é que o 4.2.3 usa um kNN?**
A 3.3 mede associação (EDA); o 4.2.3 pergunta porque é que uma imputação é **errada**, e o erro só se vê
inteiro no modelo do projeto. Por isso ficam as duas medidas. A estatística: sozinha, a `Duration` não tem
associação com o quadrante (Kruskal–Wallis p ≈ 0,74, ε² ≈ 0), a mediana global mantém-na assim, e a
mediana do quadrante **inventa** uma associação significativa (p ≈ 0,0002). O kNN: o macro F1 duplica.
Decisão #34. Evidência: `reports/tables/4.2.3_duration_associacao.csv`.

**Se o score duplica, porque é que o ε² é só 0,02?**
Porque medem coisas diferentes. O Kruskal–Wallis vê as medianas dos grupos a deslocar-se, e os quatro
valores imputados são parecidos (199–219 s). O kNN lê o valor **exato**: 270 músicas com um de quatro
valores repetidos, um por quadrante, são para ele o rótulo escrito na coluna. O teste diz que a
associação é falsa; o kNN diz quanto custa.

**E o `Genres`? A falta também depende do quadrante.**
Testámos: imputar pela moda do quadrante não inflaciona, porque a moda é `Pop/Rock` nos quatro. O perigo
não é imputar "por classe", é o valor imputado diferir entre classes.

---

## 4.3 — Erros (notebook 04)

**Como encontraram os erros "sem estatística"?**
Com regras cujo limite vem do domínio, não dos dados: a `Duration` não pode ser mais curta do que o
excerto de 30 s nem mais longa do que um CD (4800 s); um ano não pode ser depois de 2026; e as relações
que o dicionário promete ("never later than", "same number"). Evidência: `ecac.cleaning.ERROR_RULES`,
`reports/tables/4.3_regras.csv`.

**Porque repararam a `Duration` em vez de a pôr em falta?**
Os valores errados formam dois blocos isolados (2,5–5,9 e 52 000–367 000), sem nada entre eles e as
durações normais: é a mesma grandeza em minutos e em milissegundos. A conversão dá 151–356 s e 52–367 s,
durações de canção normais. Pôr em falta deitava fora 60 valores recuperáveis e subia a falta para ~37 %.
O risco (uma unidade mal identificada) mede-se em 6 com o `truth/`. Decisão #24.

**Dêem um exemplo de 4.3.2: um valor impossível só ao lado de outra coluna.**
`LowestYear` 1991 com `ActualYear` 1979: cada ano sozinho é normal, mas o dicionário diz que a primeira
edição nunca é depois do ano usado. A regra apanha 38 em dev.

**Nesses 38, como sabem qual dos dois anos está errado?**
A terceira data desempata: em 36 o `Year` coincide com o `LowestYear`; nos outros 2, `LowestYear` ≤ `Year`
bate certo. É sempre o `ActualYear` que quebra a regra, por isso é ele que passa a em falta, e a regra das
irmãs recupera-o do `Year`. Decisão #26.

**Tags e pesos com nº de itens diferente: porque apagam os pesos e não as tags?**
Não se sabe qual está errada (há casos nos dois sentidos). As tags são a informação útil (e os `Styles`
ainda imputam o `Genres`); os pesos são secundários e quase constantes. Decisão #25.

**Há algum erro que as regras não apanhem?**
Sim: 3 músicas com `ActualYear` = 1900 e sem `LowestYear` (ex.: *Say I*, Christina Milian, `Year` 2006).
1900 é um ano possível e nenhuma relação do dicionário o contradiz. Só a distribuição conjunta o revela
(4.4.6).

**O alvo pode estar danificado?**
Verificámos em dev: `Valence` e `Arousal` estão em [0, 1] e o `Quadrant` coincide sempre com o lado de 0,5.
O alvo só se verifica; nunca entra como feature.

---

## 4.4 — Outliers (notebook 05)

**Que critérios univariados usaram, e porque discordam?**
O z-score, o z-score modificado (MAD) e as cercas de Tukey, nas quatro colunas numéricas e só sobre os
valores observados (um NA é falta, não um outlier: tratá-lo como zero criaria um pico que domina a média).
Discordam porque estimam a dispersão de maneiras diferentes: a média e o desvio são eles próprios
arrastados pelos extremos; a mediana, o MAD e os quartis não. Evidência:
`reports/tables/4.4.1_criterios.csv`, `reports/figures/4.4.1_criterios.png`.

**Porque é que o z-score não assinalou um único valor no `Year`?**
Mascaramento, no caso mais limpo possível. As cercas do z-score são [1952,0 · 2034,1] e a música mais
antiga de dev é de 1953: fica mesmo por dentro. O desvio de 13,7 anos está inflacionado pela mesma cauda
antiga que devia assinalar. Os dois critérios robustos assinalam 34 (MAD) e 28 (Tukey).

**Porque é que o Tukey é o mais apertado na `Duration` e o mais largo no `ActualYear`?**
Porque as cercas dependem do IQR, e o IQR muda de coluna para coluna. Na `Duration` são 70 s, estreito
face à cauda longa: as cercas ficam em [65,8 · 346,4] e assinalam 26 valores contra 10 do MAD. No
`ActualYear` o Q1 está em 1983 e o IQR sobe para 20 anos, a cerca inferior desce para 1953 — abaixo de
todo o bloco dos anos 50 — e assinala só 4, contra 31 do MAD.

**Que espaço usaram no multivariado, e porque deixaram o `LowestYear` de fora?**
`Duration`, `Year` e `ActualYear` padronizadas, nas 434 linhas de dev completas nas três. O `LowestYear`
correlaciona 0,929 com o `Year`, por isso acrescenta pouco, e exigi-lo deixaria 324 linhas em vez de 434
e eliminaria os quatro registos com `ActualYear` anterior a 1950 — nenhum deles o tem preenchido, e são
precisamente o objeto da secção. Decisão #28.

**Como justificaram os parâmetros?**
DBSCAN: `min_samples` = 6 (2 × dimensão) e `eps` = 0,6, lido do joelho da curva da distância ao 6.º
vizinho, que é plana até cerca do ponto 400 e sobe a pique a partir daí. k-means: k = 2, o máximo da
silhueta (0,550 contra 0,465 em k = 3); o cotovelo da inércia é ambíguo entre 3 e 4 e a silhueta
desempata. Evidência: `reports/figures/4.4.2_parametros.png`.

**Porque é que o k-means nunca assinala as 43 músicas antigas?**
Porque obriga cada ponto a pertencer a um centróide e mede a distância a esse centróide. As 43 estão
juntas — distância média 0,88 dentro do grupo, mais compacto do que o próprio bloco principal (1,51) — e
a 3,37 dele: atraem um centróide para junto de si e nenhuma fica longe do seu próprio centro. Assinala
zero delas para todo o k de 2 a 6, enquanto assinala 9 a 14 dos 21 pontos isolados. O DBSCAN faz uma
pergunta local (quantos vizinhos há dentro do raio) e dá-lhes etiqueta de cluster, não de ruído.

**O que muda essa distinção na decisão de apagar?**
Um ponto sozinho é uma anomalia individual, que se inspeciona um a um. Um grupo coerente de 43 é uma
subpopulação: 10 % das linhas completas e todo o segmento anterior a 1977. Apagá-lo enviesaria tudo o que
vem a seguir contra a música antiga. Logo o critério de apagar tem de assentar em isolamento, não em
distância ao centro. O pior dos mundos seria o univariado: leva 12 das 43 pelas colunas de ano e deixa as
outras 31, mutilando o grupo sem nunca o reconhecer como grupo.

**Qual é o registo de 4.4.4, e quem o encontrou?**
Count Basie, *My Kind of Girl*: `Duration` no percentil 87 e `Year` no percentil 4. Nenhum dos dois
valores é extremo; os dois juntos não têm vizinhos. Encontrou-o o DBSCAN. Não o encontrou nenhum critério
univariado, nenhuma regra de defeito de 4.3, e também não o k-means com k = 2 (só com k = 5, que é o k com
a pior silhueta). São seis registos no total, todos música antiga com durações invulgares para a sua
época. Evidência: `reports/figures/4.4.4_so_no_conjunto.png`.

**Encontraram outliers e não apagaram nenhuma linha. Porquê?**
Porque nenhum deles é impossível, e invulgar não é errado. As 26 durações extremas estão todas dentro de
[30, 4800] s, os limites de domínio de 4.3, e os `Styles` explicam-nas uma a uma: Hardcore Rap e Hardcore
Punk abaixo de 90 s (*Bacdafucup*, dos Onyx, 48 s), Electric Texas Blues e
Disco acima de 400 s. Os erros de unidade já tinham sido convertidos em #24. Um critério condicional por
género não serve de substituto: só salvaria 8 das 26, porque há 35 géneros e `Pop/Rock` sozinho é 31 % das
observações. A proteção contra a influência dos extremos passa para o pipeline — padronização dentro do
fold e k > 1 no kNN — em vez de sair do dataset. Decisão #29.

**Qual é a diferença entre um erro e um outlier?**
Um erro é um valor que não devia estar ali; um outlier é um valor invulgar. Cruzam-se, mas nenhum contém o
outro, e os quatro casos existem todos em dev: *Summer Days* com `Duration` 367 000 (erro **e** outlier,
a 6,3 desvios); *Long Tall Texan* com `Year` 1996 = `LowestYear` 1996 > `ActualYear` 1973 (erro que só uma
regra entre duas colunas apanha — 28 dos 38 casos desta regra são invisíveis a todos os critérios);
*Say I* com `Year` 2006 e `ActualYear` 1900 sem `LowestYear` (nenhuma regra compara estas duas colunas, e
o par difere 106 anos quando 92 % dos pares diferem 0); e o Count Basie acima (outlier que não é erro).
Evidência: `reports/tables/4.4.6_erro_vs_outlier.csv`.

**O que fica de fora da vossa análise multivariada?**
462 das 896 músicas (52 %) têm pelo menos um dos três valores em falta e são invisíveis a qualquer método
multivariado — este é o limite da secção, não um detalhe. Entre elas estão duas das quatro músicas com
`ActualYear` anterior a 1950 (Bruno Mars, David Bowie), que não têm `Duration` nem `Year`: a essas só um
critério univariado ou uma regra lá chegam.

**As notas põem o Mahalanobis em primeiro lugar para várias variáveis. Porque não é ele o detetor?**
Porque é ele, aqui, que falha. Calculámo-lo como contraste (notas, 4.3.2): o estimador clássico assinala
7 músicas e **nenhum** dos seis registos de 4.4.4 — está mascarado, como as notas avisam que acontece
quando a média e a covariância se estimam dos dados contaminados. O robusto (MCD) depende muito do `support_fraction`, e
nenhum valor consegue as duas coisas ao mesmo tempo: com 0,50 apanha 5 dos 6 e arrasta 32 das 43
músicas antigas de 4.4.3; com 0,75, a referência que usamos, apanha 5 e arrasta 33; com 0,90 poupa
as antigas (só 4) mas deixa de apanhar nenhum dos seis. A razão está nas próprias notas, em 4.3.4: o
Mahalanobis supõe um único núcleo elíptico, e o score por centróide, ao contrário dele, aguenta uma
região normal multimodal. O nosso dev é bimodal — música recente e música antiga — e o MCD trata a
segunda moda como contaminação; o DBSCAN dá-lhe etiqueta de cluster. Decisão #33. Evidência:
`reports/tables/4.4.4_mahalanobis.csv`.

---

## 4.5 — Media (notebook 05)

**O que inspecionaram, e porquê nas 1323 e não só em dev?**
As capas e os excertos de áudio, lidos dos próprios ficheiros: dimensões, modo de cor, peso, MD5;
duração, taxa de amostragem, canais, MD5, e a energia do sinal descodificado. Contar e medir ficheiros
não ajusta nada ao teste (é a decisão #4, da 2.2), e olhar só para dev esconderia as capas em falta do
teste. As decisões, essas, saem de dev.

**Faltam 109 capas. Isso ameaça a avaliação?**
Não. A falta não depende do quadrante (χ² = 1,6, p = 0,65) e reparte-se entre 7,2 % em Q2 e 11,1 % em
Q3. Verificámos em vez de assumir, porque na 2.2 uma falta aparentemente alinhada com uma classe era
afinal uma cópia local incompleta (decisão #22).

**Os excertos são todos de 30 segundos?**
Quase: 26,27 a 30,48 s, mediana 30,06, com 22 fora da janela 29–31 s. Há ainda 2 ficheiros mono e três
taxas de amostragem (32 kHz em 948 músicas, 22,05 kHz em 269, 44,1 kHz em 106). Nenhuma destas
propriedades depende do quadrante — a taxa de amostragem dá χ² = 4,5, p = 0,61.

**Como sabem que nenhum excerto está mudo?**
Porque o cabeçalho não o diria: um mp3 pode declarar 30 s de silêncio. Descodificámos os 1323 e medimos
energia e silêncio em janelas de 0,1 s. Nenhum tem rms zero e nenhum passa de 3,7 % de silêncio; a
energia vai de 0,017 a 0,393. Já 493 têm pico a 1,0 ou acima — masterização comprimida, não defeito, mas
a 10.1 tem de saber que as features de dinâmica saturam em mais de um terço do corpus.

**As capas repetem-se. É uma fuga para o teste?**
Há 79 imagens byte a byte iguais, em 179 músicas. 26 grupos atravessam dev/teste (32 músicas de dev,
30 de teste) e em 22 deles todas têm o mesmo quadrante: com features da capa, essas 30 músicas de teste
teriam no treino uma imagem idêntica com o mesmo rótulo. Mas verificámos com a chave de artista de 4.1.5
e **nenhum** desses 26 grupos envolve artistas diferentes — é o mesmo artista dos dois lados, e a
partilha de artista com o teste já era conhecida. A capa acrescenta intensidade, não natureza. Por isso
propomos medir o efeito na 14, com e sem essas músicas, em vez de mexer na partição de teste.

**E dentro de dev?**
38 grupos, 86 músicas, 36 deles todos no mesmo quadrante. O grupo da CV da decisão #16 já junta 77 dos
79 grupos, por serem do mesmo artista; a decisão #31 acrescenta "mesma capa" para fechar os dois que
faltam.

**Que dois são esses?**
Uma compilação da Motown (Barbara McNair, The Contours, Marvin Gaye, todos Q3), e `The Heptones` /
`Heptones, The` — o mesmo artista, que o `artist_key` não junta porque não trata a inversão com vírgula.
A capa revelou uma falha da normalização de 4.1.5 por um caminho independente dos nomes.

**E já está resolvido?**
Sim, decisão #37. O `artist_key` passou a desfazer o `, The` no fim, e a regra apanhou mais dois artistas
partidos que a capa não mostrava (`Cure, The` / `The Cure`, `Verve, The` / `The Verve`). As outras vírgulas
são parte do nome (`Earth, Wind & Fire`, `Harry Connick, Jr.`) e ficam. O grupo da CV liga também as capas
iguais, o que só junta a compilação da Motown. Em dev ficam 594 grupos (eram 599). Só o `group` muda:
nenhuma linha, nenhum valor.

**E o áudio repetido?**
2 ficheiros byte a byte iguais, em 4 músicas, antes do dedup — e **zero** depois. A decisão #11 procurou
exatamente isto por MD5 e a #17 e a #14 retiraram as cópias. Serve de verificação independente ao
trabalho de 4.1.

**Porque é que a duração do excerto não pode ser feature?**
Porque o efeito mede o corte do corpus, não a música: a diferença entre as médias dos quadrantes é de
0,067 s (29,88 s em Q1 contra 29,95 s em Q4), 1,6 % da amplitude observada. É a mesma lógica da
decisão #5, que proibiu as features derivadas do caminho dos ficheiros.

E deixá-la entrar não seria inofensivo. O desvio-padrão da duração em dev é 0,408 s, por isso depois
da padronização dentro do fold esses 0,067 s valem 0,16 desvios, e o kNN pesa-os tanto como pesa
qualquer outra feature padronizada: um artefacto da construção do corpus ficaria com o mesmo voto que
uma propriedade da música. O Kruskal-Wallis (p = 0,0088) entra só como confirmação de que a diferença
é sistemática, e fica mesmo no limite de α = 0,01 — a decisão não assenta nele. Decisão #32.

---

## 4.6 — O dataset limpo (notebook 06)

**O que é o dataset limpo?**
As decisões de 4.1 a 4.5 aplicadas a dev e ao teste, em cinco passos: duplicados e grupos (4.1); sentinelas e
erros (`fix_errors`, 4.2/4.3); as 8 colunas que ficam (#9); nenhuma linha retirada por 4.4/4.5 (#29); e a
imputação (#19–#21). Ficam as mesmas 896 músicas de dev e 409 de teste que saíram de 4.1. Evidência:
`ecac.data.load_cleaned_dataset`, `reports/tables/4.6.2_custo.csv`.

**Como é que o teste é limpo "com as mesmas regras, ajustadas no resto"?**
Os passos 1–4 são regras, não aprendem nada: aplicam-se igual às duas partições. Só o passo 5 aprende
(medianas, mapa estilo → género), e é ajustado nas 896 músicas de dev; o teste recebe esses valores. Depois
das regras, nenhuma regra de correção volta a disparar em nenhuma partição.

**Imputam no dataset entregue e dentro do pipeline. Não é uma contradição?**
Não: é a mesma regra a duas escalas. Em 4.6 o "resto" é dev, e o imputer só vê dev antes de limpar o teste.
Dentro da CV, cada fold de validação faz de teste, e o imputer volta a ser ajustado só no treino desse fold.
Por isso há dois ficheiros: o não imputado (`metadata_clean.csv`) para as experiências, com o imputer no
pipeline; o imputado (`metadata_clean_imputed.csv`) é o entregável de 4.6.1. Usar o imputado numa CV deixaria
as músicas de validação entrar nas medianas. Decisão #35.

**O que custou cada decisão?**
Só a 4.1 retira linhas (36 de dev, 7 de teste). A #9 é a que mais informação tira (19 das 27 colunas), mas é a
que evita o leakage. Entre as que mexem em valores, a imputação é a maior: em dev, 479 datas preenchidas pela
irmã, 213 pela mediana, 270 durações pela mediana e 94 géneros pelos `Styles`. O custo é o de qualquer
imputação: valores iguais entre si que o kNN vê como músicas parecidas.

**E a possível letra trocada (*Getting Closer* / *Getting Better*)?**
Não se faz nada. A música de dev já saiu pela #14; corrigir a de teste obrigaria a decidir pelo conteúdo do
teste. No máximo afeta as features de letra de uma música de teste. Decisão #36.

---

## 5 — Distribuição de classes (notebook 06)

**Qual é a distribuição e o rácio?**
Em dev (896 músicas após 4.1): Q1 40 %, Q3 38 %, Q2 12 %, Q4 10 %; a maior tem 4,1 vezes a menor (4,16
antes da limpeza: o desequilíbrio é do dataset, não dos duplicados). Já sobre o dataset de 4.6, que não retira linhas além das de 4.1. Evidência:
`reports/figures/5.1_classes.png`, `reports/tables/5.1_distribuicao.csv`.

**Que métricas deixam de ser informativas?**
A accuracy e o F1 ponderado, que pesam cada classe pelo tamanho: responder sempre Q1 dá accuracy 0,40, mais
do que adivinhar com as proporções (0,33). O macro F1 e a accuracy equilibrada dão o mesmo peso às quatro
classes e põem esse classificador no fundo (0,14 e 0,25). Exemplo nosso: o kNN só com a `Duration` (4.2.3) tem
accuracy 0,34, abaixo da maioritária, mas macro F1 0,25, acima dela.

**Quanto obtém o classificador maioritário?**
Accuracy 0,40 e macro F1 0,14: F1 de Q1 ≈ 0,57 (precisão 0,40, recall 1), das outras 0; 0,57 / 4 ≈ 0,14. É o
chão do projeto em macro F1. Calculado nos mesmos folds artist-disjoint (`make_cv`); com a classe
maioritária o tipo de fold quase não importa. Evidência: `reports/tables/5_baselines.csv`.

---

## 6 — Avaliação da limpeza (notebook 07)

**Quando abriram o `truth/`, e o que fizeram com ele?**
A 2026-11-07, depois de todas as decisões de limpeza (#1–#37) estarem tomadas, e só no notebook 07 (regra 5).
O `truth/` mede, não decide: nada do que lá se encontrou mudou as regras de 2–5. Uma falha encontrada fica
registada (#38). Avaliámos só dev; as 336 células danificadas do teste ficaram por olhar (regra 1).

**Como avaliaram os detetores (6.1)?**
Como classificadores de células: assinalado e no `truth/` = encontrado; no `truth/` e não assinalado =
falhado; assinalado e fora do `truth/` = nunca danificado. Esta última contagem não é um falso positivo
automático: o dataset publicado tem defeitos próprios, que o `truth/` não regista. Evidência:
`reports/tables/6.1_familias.csv`, `6.1_detetores.csv`, `reports/figures/6.1_recall_familia.png`.

**O que funcionou?**
As regras de domínio de 4.3: encontram todos os C1, C2, C4, C6 e C7 (137 células) sem nenhum alarme falso,
e as reparações de unidade devolvem o valor original em 64 de 64. Os duplicados exatos (A1) são 18 de 18. A
chave de 4.1 junta a grafia danificada com a original em 81 de 81 artistas (sem a #37 seriam 77) e em 64 de 65
títulos.

**O que falhou?**
Três coisas. `ActualYear = 1900` é uma sentinela que a nossa lista não tem: 6 das 9 foram apanhadas por acaso
pela regra do par, 3 ficam no dataset limpo (#38). Um apóstrofo curvo (`I’ve`) que o `normalize_text` apaga em
vez de normalizar. E os outliers H1, H2 e H4: dois estão na `Relevance`, que descartámos (#9), e o terceiro é
um `LowestYear` deslocado 5 anos, que não se destaca em nenhuma coluna.

**Porque não corrigiram o 1900?**
Porque a correção viria do `truth/`, e o `truth/` é o instrumento que mede a limpeza: se o usássemos para a
afinar, deixava de a poder medir. Custa 3 células de 896. Se o grupo quiser corrigir, é uma decisão nova,
declarada como tomada com o `truth/`.

**Para que serve a curva precisão–recall?**
Para mostrar porque é que o ponto de operação é a regra e não um limiar estatístico. Na `Duration` a regra
fica em precisão 1 e recall 1; o melhor critério de 4.4 (Tukey) também chega ao recall 1, mas a 0,88 de
precisão; o z-score só vê metade (os milissegundos inflacionam o desvio). No `ActualYear`, nenhum critério
univariado passa de recall 0,30, porque um C6 é "banal sozinho, o par é que é impossível". Evidência:
`reports/figures/6.1_precisao_recall.png`.

**Como escolheram os dez registos de 6.2?**
Ao acaso (`SEED`), estratificados pelos detetores de erro (4.3, DBSCAN, univariado), na proporção de cada
população. Nenhum é erro: cinco extremos legítimos (durações longas em estilos de faixas longas) e cinco
de subpopulações reais (sobretudo a música antiga do grupo de 4.4.3). Apoia a #29: apagar o que o 4.4
assinala apagaria música verdadeira. Evidência: `reports/tables/6.2_dez_registos.csv`.

**E o `Sample = 0`, que a regra de 4.3 assinalava?**
Era a regra que estava mal formulada, não o dado. O dicionário diz "amostra disponível na recolha", e as 5
músicas com `Sample = 0` têm todas o `SampleURL` vazio: a coluna é coerente. Custo nulo, porque estava
descartada (#9).

**Que imputação ganhou em 6.3?**
A nossa (regra das irmãs + mediana): erro médio de 0,9 anos e 94 % exatos no `ActualYear`, contra 9,8 anos
da mediana global e 2,3 do `KNNImputer`. Acerta todas as 198 células com uma data irmã; o erro vem das 13
sem nenhuma data. Nos 61 valores errados que o 4.3 apagou, recupera o ano real em 97 %. A mediana do
quadrante, além de proibida, não estima melhor (9,7). Evidência: `reports/tables/6.3_imputacao_actualyear.csv`.

**O diagnóstico dos mecanismos de falta (4.2.1) estava certo?**
Em parte. `Relevance` MCAR: certo. `Genres`: a dependência do quadrante estava certa, o nome não (MAR sobre o
alvo, não MNAR). `ActualYear`: falhámos, e era evitável. A falta depende do número de músicas do artista
(p = 3e-5), uma coluna que tínhamos mas que não testámos. `Duration`: o "MAR (ano)" descreve a falta natural.
A injetada é MNAR (as apagadas eram mais longas, 257 s contra 205 s), e isso não se pode ver nos dados
observados. Custo medido: a mediana subestima essas durações em 79 s em média. Evidência:
`reports/tables/6.4_mecanismos.csv`.

**O que se conclui para as colunas sem verdade (6.4)?**
A precisão de uma regra é uma propriedade da lógica, por isso transfere-se; o recall só vale para os
padrões que alguém pensou procurar (o 1900 passou). Um valor assinalado pelo 4.4 não é evidência de erro. A
regra das irmãs transfere-se para qualquer data com irmã, mas a mediana não: é boa numa coluna MCAR e enviesada
numa MNAR, e sem verdade não se sabe qual das duas é. E "não depende de nada do que testámos" não é o mesmo que
MCAR.

**Com que confiança?**
Pouca nos casos pequenos: 11 de 11 (C4) só garante, a 95 %, um recall acima de 0,74 (Wilson). Os H têm uma
célula cada: são exemplos, não taxas. Evidência: `reports/tables/6.4_recall_intervalos.csv`.

---

## 7–8 — O classificador e o protocolo de validação (notebook 08)

**Sobre que dados corre o baseline? Não devia ser sobre o dataset limpo?**
Não: o enunciado pede "the numeric columns of metadata.csv *as read*" (7.1), e a Exp. 2 (secção 9) começa
em "raw" e só depois limpa. As 914 músicas de dev, só sem as 18 linhas repetidas por inteiro (#10); nenhuma
outra regra de 4.1–4.5. Por isso a #35 ganhou uma ressalva (#46): o limpo é a entrada a partir do passo
"cleaned" da Exp. 2.

**Que colunas entram, e porquê não só as que o pandas lê como número?**
`Duration`, `Year`, `LowestYear`, `ActualYear` (#45). O pandas só lê como número a `Duration` e colunas com
fuga ou descartadas (`Relevance`, `num_MoodsAll`, `num_Genres`, `Sample`, regra 4). `Year` e `LowestYear`
estão escritos como datas: lê-se o ano e nada mais. A razão é a Exp. 2: o passo raw → cleaned tem de mudar
só a limpeza, e para isso as colunas têm de ser as mesmas 4 do dataset limpo. Sentinelas, milissegundos e
anos impossíveis ficam: limpá-los é o passo seguinte. Evidência: `reports/tables/7.1_entradas.csv`.

**O que é uma "condição"?**
O melhor que um pipeline consegue com os hiperparâmetros escolhidos dentro de cada fold, só na parte de
treino, sobre a mesma grelha de 64 configurações, e avaliado na parte que não viu (CV aninhada, `evaluate`).
Nunca um pipeline com um k congelado. Notas, 8.10; Lecture 5, slide 16.

**Porque é que k = 5 e a condição discordam (7.2)?**
A condição tem mais macro F1 (0,289 contra 0,272) e menos accuracy (0,372 contra 0,399). Escolhe por macro
F1, que pesa as 4 classes por igual, e acaba em k = 1 ou 3: vizinhanças pequenas dão previsões às classes
pequenas (Q4: 7 → 66 previsões) à custa de Q1, a maior. Perder Q1 custa accuracy; ganhar Q4 dá macro F1.
O k = 5 tem a accuracy de "prever sempre Q1" (0,400), mas o dobro do macro F1 (0,272 contra 0,143).
Evidência: `reports/tables/7.2_baseline.csv`, `7.2_por_classe.csv`, `reports/figures/7.2_confusao.png`.

**Porque é que escolher k nos folds que se reportam não sobrevive ao teste (7.3)?**
Porque o número reportado é o máximo de 64 estimativas ruidosas dos mesmos folds, e o máximo de coisas
ruidosas é otimista. Deu 0,300 contra 0,289 aninhado (+0,011); o melhor ponto é um pico isolado na curva
(0,281 → 0,300 → 0,271), o desenho do ruído. O teste não entrou nessa escolha, por isso o pico não se repete.
Aqui é pequeno porque se escolhe numa só grelha de um só modelo; cresce com o número de escolhas (11–12).
Evidência: `reports/tables/7.3_aninhado.csv`, `reports/figures/7.3_curva_k.png`.

**O que diz um k que muda (7.4)?**
Que mudou a geometria do espaço: o melhor k é a escala a que o rótulo é consistente entre vizinhos. Por
isso cada condição volta a escolher o k, em vez de o herdar de outro espaço. No baseline o k pequeno também
vem da métrica (macro F1 premeia previsões para as classes pequenas), não só do espaço.

**Que diferença deu a Exp. 1 (8.1)?**
Estratificada 0,289 ± 0,021, artist-disjoint 0,271 ± 0,054: +0,018, no sentido esperado mas menor do que o
desvio entre folds da artist-disjoint. Duração e ano reconhecem mal o artista; a diferença deve crescer com
features que o reconhecem (capas repetidas, timbre) — previsão a verificar em 10–12. Evidência:
`reports/tables/8.1_protocolos.csv`, `8_hiperparametros.csv`.

**Que pergunta responde cada estimativa (8.2)?**
Estratificada: uma música nova de um catálogo cujos artistas o modelo já conhece em parte (46 % das músicas
de validação têm o artista no treino). Artist-disjoint: uma música de um artista que nunca viu (0 %).
Evidência: `reports/tables/8.3_artista_partilhado.csv`.

**Que estimativa deve o teste reproduzir (8.3)?**
A estratificada. O teste foi sorteado sem olhar ao artista, e 49–55 % das músicas de teste têm o artista em
dev (3.5), perto dos 46 % da CV estratificada. Na 14, um score de teste acima da estimativa artist-disjoint
é o esperado, não sorte nem sobreajuste.

**Que protocolo usam daqui em diante (8.4)?**
Artist-disjoint (#47): a aplicação da 16 recebe músicas "que ainda não estão em nenhum catálogo" (16.4), e
este protocolo não premeia representações que reconhecem o artista, o que tornaria injusta a comparação
entre representações em 10–12. Custa um score mais baixo e mais instável (desvio 0,054 contra 0,021).

**Onde é que a regra dos 4 de 5 folds vale, e onde não vale?**
A regra da #47 lê a diferença entre **duas condições fixadas antes** de se olhar para os números: aí, 4 de 5
é uma leitura honesta da variação entre folds e não há comparações múltiplas para corrigir. Aplicada como
**filtro a muitas entradas**, não serve sem correção para testes múltiplos: se nenhuma entrada importasse,
cada fold era uma moeda ao ar e passar ≥ 4 de 5 tem probabilidade 6/32 = 0,19 — com as 78 entradas da 15.1
são ~15 esperadas por acaso (e ~2,4 a 5 de 5); passaram 15 e 3. Juntar "queda média positiva" não salva,
porque está correlacionado com a contagem de folds. Nesses casos usa-se Holm, como fiz na 10.3 e na 10.4
(762 dimensões e 527 tags, Kruskal–Wallis com Holm a 1 %), ou diz-se que a lista é exploratória.
Onde **não** é preciso invocar isto: na 14.2, o `PriorKNN` fica fora do modelo final porque a 4 de 5 não há
separação, e sem separação fica a condição mais simples (#67) — não por causa de testes múltiplos. Observação
do Emerson no #80, a 2026-11-28; a distinção entre os dois usos é do Gonçalo, na revisão do #82.

**Porque é que o grupo da Exp. 1 não é o `group` da 4.6?**
Porque a Exp. 1 corre sobre as 914 músicas cruas e o `group` da 4.6 só existe para as 896 que ficam. Aplicámos
a mesma definição (#16, #31) às 914 (`ecac.baseline.raw_groups`): 600 grupos. Os grupos da 4.6 são
calculados sobre dev e teste juntos, e 3 deles só se ligam através de músicas de teste; aqui ficam
separados, o que basta para uma CV que só corre em dev (#45).

---

## 9 — Efeito do pré-processamento (notebook 09, Exp. 2)

**O pré-processamento melhorou o score?**
Não de forma que se consiga demonstrar. Do `raw` ao `scaled` o macro F1 vai de 0,271 a 0,280: **+0,009**,
menos de um quinto do desvio entre folds do ponto de partida. Como todas as diferenças (0,007 a 0,021) são
menores do que os desvios (0,015 a 0,054), fiz a comparação emparelhada — `cleaned`, `imputed` e `scaled`
têm as mesmas 896 músicas e portanto correm nos mesmos folds. Nem assim: a imputação está à frente em
**2 de 5 folds** apesar da média positiva, e a padronização, a melhor, em 4 de 5. **Nada se separa do
ruído**, e é a ressalva que deixei escrita na #47 aplicada ao meu próprio resultado.
O que *é* inequívoco não está na coluna do score: o desvio desce de forma monótona, **0,054 → 0,037 →
0,024 → 0,015**. Aqui o pré-processamento compra estabilidade, não acerto — e é isso que vai permitir
separar as nove células da grelha da 12. Evidência: `reports/tables/9_experiencia2.csv`,
`9.1_emparelhado.csv`, `reports/figures/9.1_passos.png`.

**O `raw` tem 914 linhas e o `cleaned` 896. Isso não invalida a comparação?**
Enfraquece-a, e está dito na leitura da 9.1: a diferença `raw → cleaned` mistura "menos 18 linhas" com
"valores corrigidos". É inevitável, porque tirar duplicados *é* parte da limpeza. A 9.4 separa as duas
coisas, medindo a família 4.1 (só linhas) à parte das outras.

**9.2 — Que passo moveu mais, e porque é decisivo para o kNN em particular?**
A padronização: +0,015, mais do que os outros dois juntos, e é também a que mais encolhe o desvio
(0,024 → 0,015). É decisiva para o kNN porque o kNN não tem parâmetros ajustados: só soma diferenças
coluna a coluna, e numa distância euclidiana o peso de cada coluna é proporcional à sua variância. A
`Duration` tem desvio-padrão de 62,9 s e as três colunas de anos entre 13,0 e 15,5, logo a `Duration` vale
sozinha **87 % da distância** e as três datas juntas 13 %. Sem padronizar, o modelo procura vizinhos pela
duração da faixa, que é das quatro a que menos tem a ver com emoção; depois, pesam 25 % cada. Para uma
árvore de decisão seria irrelevante, que corta cada coluna à sua própria escala e não soma nada entre
colunas. Evidência: `reports/tables/9.2_escalas.csv`.

**9.3 — A ordem dos passos importa? Dá um caso deste dataset.**
Importa, e o caso está construído dentro do código: tanto o `ecac.cleaning.error_masks` como o `fix_errors`
começam por `sentinels_to_na`, e a docstring diz porquê. A razão são as **88 sentinelas da `Duration`** —
60 a `0`, 21 a `-1`, 7 a `9999`. Se a regra de unidades de 4.3 ("< 30 s → × 60", "> 4800 s → ÷ 1000") fosse
avaliada sobre a coluna crua, as 7 músicas com `9999` ficariam com **9,999 s**, uma duração de aspeto
plausível que passaria por valor real e entraria na mediana da imputação, e as 21 com `-1` ficariam com
−60 s. A dependência existir é a prova de que a ordem importa. Medi o custo de a ignorar: aplicando só a
4.3, ficam 730 valores em vez de 642, com mínimo −1 e máximo 9999, e o desvio-padrão passa de **63 s para
961 s**. Há um segundo caso no mesmo sítio: imputar antes de corrigir unidades encheria a mediana com
valores em milissegundos (até 367 000, #24). Evidência: `reports/tables/9.3_ordem.csv`,
`9.3_duration_por_ordem.csv`.

**9.4 — Que parte da limpeza se pagou a si própria?**
A **4.1, os duplicados**: +0,021, o maior ganho de toda a experiência. Mas o sinal forte não é o score, é o
**k, que salta de 1 para 7**. Com as cópias presentes, o vizinho mais próximo de uma música é muitas vezes
a sua própria cópia e `k = 1` acerta sempre; tiradas as 18, `k = 1` deixa de compensar e o modelo precisa
de sete vizinhos — deixou de poder memorizar. A 4.2 dá +0,012 e a 4.3 **−0,015 face à 4.2** (a 4.3 inclui
sempre a 4.2, pela razão da 9.3), o que é coerente com o `cleaned` inteiro ter ficado abaixo do `raw`.
As famílias não somam: +0,021 +0,012 −0,015 daria ≈ +0,018 e o `cleaned` dá −0,014 — as regras interagem.

**Porque é que a 4.4/4.5 dá exatamente 0,0000?**
Porque é a mesma condição que o `raw`, de propósito. A decisão #29 estabeleceu que a 4.4 assinala e
documenta mas não altera uma única célula. A linha existe na tabela para mostrar isso: o zero é a
confirmação da #29 à quarta casa decimal, não um empate nem um erro.

**9.5 — A limpeza baixou o score. O que quer dizer, e fica na mesma?**
Baixaram dois passos: o `cleaned` (−0,014 face ao `raw`) e, dentro dele, a 4.3 (−0,015 face à 4.2). Três
explicações, por ordem de quanto acredito nelas. **(1)** Não quer dizer nada: a diferença está dentro do
ruído, como a comparação emparelhada mostrou. **(2)** A limpeza tira informação distintiva: a 4.3 anula
anos impossíveis e o resultado é mais valores a serem substituídos pela mediana, que é a mesma para todos
e portanto não distingue ninguém — trocar um valor errado mas distinto por um correto mas igual aos outros
pode baixar o score sem tornar o modelo pior. **(3)** A mais incómoda: **os defeitos podem prever o alvo**.
O dataset foi danificado de propósito e a 6.4 já mostrou que a falta do `Genres` depende do quadrante
(#39); se um defeito se correlaciona com a classe, limpá-lo *tem* de baixar o score.
Fica na mesma, e a (3) é o argumento mais forte a favor: se o `raw` ganha por ler o estrago, esse ganho não
existe fora deste dataset. Além disso a regra 1 obriga a limpar o teste com as mesmas regras (4.6.1), a
aplicação da 16 recebe músicas que não estão em catálogo nenhum, e o enunciado diz na grelha de avaliação
que uma decisão que baixou o score e foi mantida por boa razão vale mais do que uma que o subiu e não se
explica. E há contrapartida medida: mesmo onde a média desce, o desvio entre folds desce sempre.

---

## 10 — Áudio (10a) (notebook 10a)

**Que grupos cobriram, e porquê esses quatro?**
Ritmo (5 features), dinâmica (4), timbre (10) e harmonia (3) — 22 colunas, 4 dos 8 grupos da ref. [5]
(decisão #50). O **ritmo** é o correlato de arousal mais estabelecido em MER e dos poucos que se mede bem
em gravação misturada: o envelope de energia não precisa de separar fontes nem de identificar notas. A
**dinâmica** é o descritor mais barato das notas (6.3.2), uma passagem pelos dados. O **timbre** é onde as
notas dão mais ferramentas aplicáveis diretamente (6.3.2 o ZCR, 6.3.3 o centroide, o spectral edge
frequency e a entropia espectral, 6.3.4 os MFCC). A **harmonia** é o mais pequeno e o mais importante: é o
único que aponta à valência, os outros três apontam todos ao arousal.

**Porque não expressividade nem textura, que também estão na lista dos oito?**
Porque as aproximações baratas a esses dois grupos são colunas que já existem noutros: textura mede-se por
planura espectral, que já está no timbre; expressividade por variação de RMS e amplitude dinâmica, que já
estão na dinâmica. Pô-las como grupos à parte seria mudar a etiqueta às mesmas medições para inflacionar a
contagem — cumpria a letra do enunciado e falhava a intenção. Medi-las a sério exige análise ao nível da
nota (vibrato, articulação) ou separação de fontes, frágeis em gravação polifónica misturada. **Melodia**
exige extração de f0, pouco fiável em polifonia. **Forma** é a relação entre secções, e 30 s raramente
contêm mais do que uma.

**Os dados apoiam o eixo esperado?**
12 das 22 pela regra de desempate (o eixo com maior |ρ| parcial), mas o número agregado esconde o
resultado. Por eixo esperado: arousal **10 de 12**, nenhum 2 de 7, valência **0 de 3**. Os dados mostram
**14 features ligadas só ao arousal, 1 só à valência e 4 a nenhum**. A assimetria é o resultado principal:
a maior |ρ| com a valência em todo o domínio é **0,177** e com o arousal é **0,508** — a melhor feature de
valência é mais fraca do que a sexta melhor de arousal. As caixas por quadrante mostram-no cru: separam
Q1+Q2 de Q3+Q4 e não separam dentro de cada par (centroide ~2500–2700 Hz em Q1/Q2 contra ~1700–1780 em
Q3/Q4; razão harmónica ~0,65 contra ~0,83). **O áudio é um detetor de arousal**, e a fronteira que desenha
no plano de Russell é horizontal. Confirma o que o enunciado diz (Louro et al.) pelo lado difícil, com três
apostas explícitas na valência. Consequência para a 12: não contar com o áudio para separar Q1 de Q2 nem
Q3 de Q4. Evidência: `reports/tables/10.1_audio_associacao.csv`,
`reports/figures/10.1_audio_por_quadrante.png`.

**Puseram a harmonia lá para captar a valência. Resultou?**
Em parte, e a resposta tem duas metades. O `mode_major` **está** significativamente associado à valência
com o sinal esperado — ρ = +0,125, p = 0,0002, sobrevive a Holm sobre os 44 testes. O que não previ foi que
estivesse *ainda mais* associado ao arousal (−0,156), e por isso a regra do maior |ρ| o rotula "arousal".
A proporção de modo maior por quadrante confirma a valência por um caminho independente da correlação
parcial: **0,607 em Q1 contra 0,342 em Q2** (os dois de arousal alto) e **0,816 em Q4 contra 0,646 em Q3**
(os dois de arousal baixo) — direção certa dentro de cada nível de arousal, nas duas vezes. As outras duas
apostas falharam: o `harmonic_ratio` é a terceira associação mais forte de todo o conjunto (−0,479) mas com
o arousal (mais energia percussiva, mais arousal), e o `low_energy_rate` idem. Ganhei uma que não esperava:
o `beat_interval_sd` é a única ligada **só** à valência (−0,154) e eu classificara-a como "nenhum" —
pulsação mais irregular, valência mais baixa.

**O andamento devia ser *o* correlato de arousal e dá ρ = −0,047. Expliquem.**
Não é um resultado nulo, é um **descritor avariado**, e vê-se por dois sinais. Primeiro, os três descritores
de ritmo não concordam entre si: a densidade de ataques e a força média dos ataques correlacionam uma com a
outra, como duas medidas do mesmo fenómeno, mas o andamento não correlaciona com nenhuma (−0,04 e −0,09) —
quando três medidas do mesmo discordam, a isolada é a suspeita. Segundo, a distribuição está apertada à
volta de 117 BPM (5.º ao 95.º percentil: 92 a 162), estreita de mais para um corpus que vai de baladas a
punk: o estimador do librosa parte de um *prior* em 120 BPM e, com excertos de 30 s, parece devolver mais o
prior do que a música. Corrigir erros de oitava — a avaria clássica destes estimadores — **não resolve**
(ρ passa de −0,047 para +0,002), o que confirma que o problema não é a oitava. **Mantém-se na matriz**: a
seleção da 11 há de descartá-la dentro do fold, e tirá-la à mão agora seria escolher features pela
associação com o alvo medida em dev, que é a seleção fora do fold que a regra 2 proíbe.

**Porque é que todo o áudio é lido a 22 050 Hz mono? (decisão #48)**
Porque os excertos vêm a três taxas — em dev, 627 a 32 kHz, 191 a 22,05 kHz e 78 a 44,1 kHz — e os
descritores espectrais medem-se até Nyquist, ou seja sobre bandas diferentes (16, 11 ou 22 kHz) conforme o
ficheiro: duas músicas igualmente brilhantes dariam números diferentes só por causa da codificação. Não é
fuga — a 4.5.1 já tinha testado e a taxa não depende do quadrante (χ² = 4,5, p = 0,61) —, é comparabilidade,
e por isso o viés é ruído e não sinal. Medi-o nas 896 de dev, cada música comparada consigo própria: o
centroide desvia **+0,29 σ** nas de 44,1 kHz e a **planura espectral −1,09 σ nas de 32 kHz *e* nas de
44,1 kHz**, ou seja em 705 das 896 — a banda a mais é quase toda silêncio depois da compressão com perdas e
arrasta a média geométrica. Contra os 0,16 σ com que rejeitei a duração do excerto na #32, é quase sete
vezes mais. Reamostro para baixo e nunca para cima, para não inventar conteúdo nas 78. Evidência:
`reports/tables/10.1_taxa_amostragem.csv`.

**Porquê a janela de 93 ms?**
É o compromisso que as notas põem em 6.3.1: a janela tem de ser curta o suficiente para a propriedade medida
se poder supor constante dentro dela (estacionariedade) e longa o suficiente para a estimar — e um espetro
sobre M amostras tem resolução f_s/M. 2048 amostras a 22 050 Hz dão 93 ms e 10,8 Hz de resolução; para
timbre musical o habitual é 50–100 ms. A unidade de análise continua a ser a **música**, não a janela: cada
descritor é calculado por janela e agregado ao excerto. É de propósito, porque as notas avisam que janelas
da mesma gravação não são independentes e seriam uma variável de agrupamento — agregando, os grupos da CV
da secção 8 mantêm-se válidos tal como estão.

**22 colunas. Quantas dimensões, na verdade?**
Muito menos. São 15 os pares com |ρ| ≥ 0,7, quase todos dentro do timbre: o centroide espectral e o rolloff
a 85 % dão **0,98** — praticamente a mesma coluna, e não é acaso, ambos resumem onde está a massa do
espetro, um pela média e o outro por um percentil. Com o ZCR, a planura, a entropia e o `mfcc1` formam um
bloco entre 0,72 e 0,90: as 10 features de timbre são duas ou três direções independentes. Há ainda
redundância entre grupos — o `mfcc1_mean` correlaciona 0,77 com o `rms_mean`, porque o primeiro coeficiente
do MFCC é essencialmente a energia logarítmica (notas 6.3.4) e duplica a dinâmica. Importa porque a
distância do kNN soma as colunas: seis colunas que medem a mesma coisa fazem com que essa coisa pese seis
vezes. É o que a secção 11 existe para tratar, e um argumento para a coluna "transformada" da grelha da 12.
Não retirei nenhuma coluna: decidir pela correlação medida em dev seria seleção fora do fold.
Evidência: `reports/tables/10.1_audio_correlacao.csv`, `reports/figures/10.1_audio_correlacao.png`.

**Quanto custa produzir a matriz?**
**13 minutos** para as 1305 músicas, 0,6 s cada em paralelo. É a família mais cara das três por uma ordem de
grandeza — as letras levam ~1 s no total — porque cada música obriga a descodificar um mp3 de 30 s e a
correr sobre ele uma STFT, um cromagrama de CQT e uma separação harmónico/percussivo. A matriz sai 1305 × 22
sem um único valor em falta: o áudio é a única das três fontes que está completa (#22).

**O enunciado deixa escolher outro modelo. Porque ficaram com o fornecido? (10.2)**
Por três razões, e a primeira é do enunciado. A 10.2 exige que o modelo escolhido "must run in the base
application of **16**" — e à data da decisão a aplicação ainda não tinha sido publicada (chegou a
2026-11-30, #84; o modelo correu nela sem alterações), por isso trocar de modelo seria assumir um
risco de integração que recai só sobre mim, para ganhar o quê não se sabe. Segundo, a #51 só funciona com
os três domínios extraídos da mesma maneira e numa máquina só; um modelo meu quebrava essa simetria e
reabria a #44. Terceiro, a distância entre a tarefa de treino e a emoção é precisamente o que a **10.3**
pede para discutir, e o AudioSet dá material para isso (tem sete classes de humor musical) que um modelo
treinado já em MER não daria. Modelo identificado: **PANNs CNN14**, `Cnn14_mAP=0.431.pth`, SHA-256
`0dc499e4…34b31`, Zenodo, Kong et al. 2020, treinado no AudioSet; saem as 2048 ativações da `fc1`, congelado.
Custo: 2627 s para 2216 ficheiros (1186 ms por música), zero falhas. Evidência:
`reports/tables/10.2_audio_custo.csv`, `artifacts/features/pretrained/models_used.json`.

**São 2048 colunas contra as vossas 22. Comparação justa?**
Não, e a desproporção é menor do que parece: **1286 colunas (62,8 %) são constantes a zero** em todas as
896 músicas de dev, e 86,3 % da matriz são zeros. A camada é ReLU e o AudioSet tem 527 classes das quais a
maioria não é música (cães, motores, portas), por isso há detetores que este corpus nunca ativa. A
comparação honesta é **762 contra 22**, não 2048 contra 22. Não retirei as colunas mortas: uma coluna
constante contribui 0 para qualquer distância, logo não custa nada ao kNN, e retirá-la por ter variância
zero *em dev* seria seleção fora do fold (regra 2). Se a seleção da 11 as quiser tirar, tira-as dentro do
fold.

**A representação aprendida ganha. Quanto, e com que confiança?**
Nas mesmas folds artist-disjoint e com a mesma `KNN_GRID`: engenheiradas **0,560 ± 0,055** (acc 0,673),
PANNs como o modelo as dá **0,674 ± 0,020** (acc 0,744), PANNs padronizado 0,631 ± 0,049, engenheiradas +
PANNs 0,647 ± 0,041 (acc 0,746). Todas escolheram k = 3, manhattan, distance. **A ressalva que eu próprio
pus na #47 aplica-se aqui:** a diferença emparelhada por fold que medi foi a do PANNs *padronizado* contra
as engenheiradas, **+0,070 ± 0,064, a favor em 4 de 5 folds** — o desvio é da ordem da diferença, por isso
não separa limpo. O que separa é a versão não padronizada: **+0,114 ± 0,050, a favor em 5 de 5 folds**
(+0,073, +0,121, +0,121, +0,190, +0,064) — aí sim a diferença é maior do que a variação entre folds, e é
essa a condição que posso defender como ganho real. Juntar as duas famílias não ajuda sobre o PANNs sozinho
(+0,017 ± 0,017 sobre o padronizado), mas ajuda sobre as engenheiradas (+0,087 ± 0,055, 4 de 5). Evidência:
`reports/tables/10.2_audio_knn.csv`.

**Padronizar piorou o resultado (0,674 → 0,631). Isso não é estranho?**
Não, e é o reverso das colunas mortas. A padronização divide cada coluna pelo seu desvio; nas colunas
quase mudas — 1566 das 2048 disparam em menos de 5 % das músicas — isso amplifica ruído até à mesma escala
do sinal, e com distância manhattan **todas as colunas somam igual**. Sem padronizar, a magnitude da
ativação funciona como um peso natural: as unidades que disparam forte e muitas vezes pesam mais. Nota que
isto é uma propriedade **desta** representação sozinha; quando ela for juntada às letras e às capas na 11.4
a padronização volta a ser obrigatória (#58), senão o bloco maior domina a distância.

**O que é que a CNN14 foi treinada a fazer, e quão longe está disso reconhecer emoção? (10.3)**
Foi treinada a etiquetar 527 classes de som do AudioSet — multi-etiqueta, sons do mundo, não música em
particular. Em dev, 53 das 527 têm probabilidade média ≥ 0,01 e as 10 maiores valem 49,3 % da massa:
`music` 0,832, `singing` 0,133, `musical instrument` 0,107, `guitar` 0,073, `speech` 0,060. A distância à
emoção é **menor do que parece**, e mede-se: **as 53 classes frequentes associam-se todas ao quadrante**
(Kruskal–Wallis, Holm 1 %), com ε² até 0,553 (`lullaby`), 0,530 (`disco`), 0,477 (`punk rock`). E o
AudioSet tem **sete classes de humor musical**, todas significativas: tender 0,491, sad 0,483, exciting
0,461, angry 0,346, happy 0,230, funny 0,144, scary 0,028. A `angry_music` tem mediana **0,1190 em Q2
contra 0,0004 em Q1** — um discriminador de **valência**, que é exatamente o que faltava às engenheiradas.
Ao nível das dimensões: das 762 vivas, 105 (13,8 %) associam-se à valência e 257 (33,7 %) ao arousal.
**Esta comparação foi corrigida duas vezes, e a segunda correção inverte metade do meu argumento** (as duas
são do Emerson, no #75). A primeira: dizer que o máximo na valência é 0,315 contra 0,177 das engenheiradas
compara o máximo de 762 colunas com o de 22, e o máximo de uma amostra maior é maior mesmo com a mesma
força de relação. A segunda: a minha correção — "as 22 melhores de cada lado, pela mediana" (0,250 contra
0,070) — **tem o mesmo vício**, porque as 22 do PANNs são escolhidas *pela medida com que se comparam*.
Inflaciona menos do que o máximo, mas inflaciona.

O que resiste é a **contagem**, e em **fração** as engenheiradas ficam à frente:

| | PANNs (762 vivas) | engenheiradas (22) |
|---|---|---|
| associadas à valência | 105 = **13,8 %** | 4 = **18,2 %** |
| associadas ao arousal | 257 = 33,7 % | 17 = 77,3 % |

Ou seja: **dimensão a dimensão o PANNs não é mais forte** — a vantagem é ter **105 direções úteis na
valência contra 4**, em números absolutos, e é isso, com as sete classes de humor, que sustenta a conclusão
de que ele traz a valência que faltava. A assimetria entre eixos mantém-se nas duas representações, e nas
engenheiradas é mais extrema (77,3 % contra 18,2 %). A frase a dizer na defesa é "mais direções, não
direções mais fortes".

Uma segunda correção, do Gonçalo no mesmo PR: eu tinha escrito que "nenhuma das 22 chega perto" do ε² das
tags, mas isso comparava ε² com ρ parcial. Com `kruskal_epsilon2` nas duas, a melhor engenheirada
(`mfcc1_mean`) dá **ε² = 0,427** contra o máximo de **0,553** das tags, e **só 7 das 53** tags passam a
melhor engenheirada: as distribuições sobrepõem-se e a afirmação forte não se sustenta. O que se sustenta é
que as tags mais associadas são de género e de humor, e não de instrumento. Evidência:
`reports/tables/10.3_audio_tags.csv`, `reports/tables/10.3_audio_eixos.csv`,
`reports/figures/10.3_audio_humor.png`.

**As 527 tags não são fuga? Têm ε² até 0,55 com o quadrante.**
Não, e o mecanismo responde melhor do que a medição. No extrator do professor
(`references/ECAC_pretrained_extractors/ecac_extractors/cnn14.py`, linhas 74–75) as tags são
`torch.sigmoid(self.fc_audioset(embedding))`, ou seja **uma função do mesmo vetor de 2048** que já é a nossa
representação: uma aplicação afim seguida de uma sigmoide. Três consequências, e a terceira é a resposta
(ponto do Gonçalo na revisão do #75).

> **Por passar ao notebook:** os três números de folds que se seguem (+0,009, 0,000 e +0,031) saíram de um
> script fora do repositório, não de uma célula do 10a (ponto 2 da revisão do Emerson no #75). Até a célula
> existir, **não vão para o relatório** e, na defesa, cito-os como medição feita mas ainda não versionada.
> O mecanismo — que é o que responde à pergunta — não depende deles.

1. **Não acrescentam informação,** e isso explica por mecanismo o que eu tinha medido só empiricamente: as
   527 juntas ao vetor valem **+0,009 ± 0,037, a favor em 3 de 5 folds** — nada. Não é coincidência, é
   redundância: não há nada nas tags que não esteja nas 2048.
2. **Mas acrescentam geometria,** e isto reconcilia os três números que à primeira vista não encaixam. Em
   cru, as 7 classes de humor entre 2048 colunas valem tão pouco na distância que a diferença é
   **exactamente 0,000 nos cinco folds**; com peso igual por bloco, as mesmas 7 valem **+0,031 ± 0,030, 4 de
   5**. O que mudou não foi a informação, foi o peso dado a 7 direções do vetor que são relevantes para
   emoção. E as 527 com o mesmo peso dão só +0,009 porque o peso se dilui por 527 direções, a maioria sobre
   sons que não são música.
3. **Não são fuga,** que é a pergunta a sério: os pesos da `fc_audioset` foram aprendidos no AudioSet, com
   527 classes de som, e **nunca viram os nossos quadrantes**. O ε² de 0,55 da `lullaby` mede que uma
   canção de embalar cai preferencialmente num quadrante de **arousal baixo** — uma regularidade do mundo,
   não um atalho para o nosso alvo. Nada aqui foi ajustado em dev nem em teste. (Em **qual** dos dois,
   Q3 ou Q4, fica por calcular: o `10.3_audio_tags.csv` só guarda o ε² e o p. O Emerson esperava Q4 —
   calma com valência positiva — e eu tinha escrito Q3 sem o medir; é uma célula a acrescentar, não uma
   afirmação a manter.)

**O extrator amplia 21,3 % das músicas para 32 kHz. Não contradiz a vossa #48? (10.4)**
Contradiz num ponto só, e assumimo-lo como exceção escrita (**#69**) em vez de o esconder. **Primeiro, o que
não é contradição:** a #48 lê tudo a 22 050 Hz e corta acima de ~11 kHz, enquanto a CNN14 lê a 32 kHz e vê
até 14 kHz — portanto o extrator descarta **menos** espectro do que a nossa própria regra, não mais. A
contradição é a outra metade da #48, a que proíbe reamostrar para cima: em dev, 191 das 896 estão a
22 050 Hz e são **ampliadas**.

**E ampliar não fabrica conteúdo** (correção da revisão do Emerson no #75): uma reamostragem com filtro
anti-aliasing deixa a banda 11–14 kHz praticamente vazia, logo o modelo não lê sinal inventado — lê áudio
**sem o topo do espectro**. O custo é um buraco, não uma invenção, e isso é melhor: não há conteúdo falso a
que a rede possa reagir.

Essa assimetria dá, provavelmente, o **mecanismo** das dimensões ligadas à taxa (hipótese do Gonçalo no
#75, que não medi): a banda 11–14 kHz tem conteúdo nas 705 músicas a 32 e 44,1 kHz e está vazia nas 191 a
22,05 kHz, e é a mesma banda que na #48 enviesava a planura espectral em −1,09 desvios. Alterar o extrator
deixaria de ser o modelo fornecido e obrigaria a aplicação da 16 a reproduzir a alteração. Em vez de o
argumentar, medi-o: das 762 dimensões vivas, **61 (8,0 %) associam-se à taxa nativa** (Holm 1 %, ε² máximo
0,196, mediana 0,0022) contra **418 (54,9 %) ao quadrante** (ε² máximo 0,594, mediana 0,0312); em 145 das
762 a taxa pesa mais do que o quadrante. Como a 4.5.1 já tinha mostrado que a taxa não depende do quadrante
(χ² = 4,5, p = 0,61), o resíduo é ruído e não fuga. A consequência a dizer em voz alta: **as duas famílias
do áudio leem o mesmo ficheiro a taxas diferentes**, 22 050 Hz as engenheiradas e 32 000 Hz as aprendidas.
Evidência: `reports/tables/10.4_audio_entrada.csv`.

**Como garantem que nada foi ajustado na partição de teste? (10.6)**
Três garantias, e nenhuma depende de disciplina minha a meio do notebook. **Uma**: o modelo é congelado e
*stateless* (notas, 13.5) — não aprende nada das músicas, por isso extrair também o teste é legítimo, e
nenhum parâmetro dele vem dos nossos dados. **Duas**: o `load_learned` recebe o `dev` como argumento, logo
as linhas do teste nunca chegam a ser lidas nesta secção; e tudo o que aprende (padronização, seleção) está
dentro do pipeline avaliado pelo `evaluate`, nunca ajustado antes da CV. **Três**: a cópia é a de
referência — o `verify()` compara o SHA-256 dos quatro CSV com os versionados no código e o notebook
rebenta logo na primeira linha se não bater (#51). Confirmei ainda que a extração é reproduzível nesta
máquina: re-extraí 5 músicas e a diferença máxima para o CSV do Drive é **5,06·10⁻⁶** (relativa 6,6·10⁻⁷).

---

## 10 — Letras (10b) e tags (10.5) (notebook 10b)

**Que features das letras extraíram, e porquê estas?**
22, em três dos grupos da referência [6]: estrutura (comprimento, repetição, refrão, título), estilo
(diversidade lexical, `!`, maiúsculas, interjeições, vozes de fundo, calão, pronomes) e semântica
(valência e arousal médios das palavras pelo léxico de Warriner, palavras positivas, negativas e intensas,
negações). Só regex e Python: a aplicação da 16 tem de as recalcular, e cada dependência é um ponto de falha.
Evidência: `reports/tables/10.1_letras_features.csv`, `ecac.lyrics.FEATURES`.

**Usar o léxico de Warriner não é leakage, se os rótulos foram feitos com ele?**
Não. O MERGE aplicou as normas às tags de emoção do AllMusic; nós aplicamo-las às letras. É a mesma escala
aplicada a outra entrada. A letra é uma propriedade da música; as tags de emoção eram a anotação (por isso
descartámos o `MoodsAll`). Decisão #40.

**Os dados apoiam o eixo esperado?**
Em 12 das 22. Mas primeiro foi preciso controlar o outro eixo: em dev a valência e o arousal têm ρ = 0,58, e
com a correlação simples metade das features parecia ligada aos dois. Com a correlação parcial: a semântica é
valência (`valence_mean` 0,36, `negative_words` −0,39), o comprimento e os sinais de excitação são arousal
(0,16 a 0,29). Dez features não informam nenhum eixo (pronomes, negações, refrão…). Decisão #41. Evidência:
`reports/tables/10.1_letras_associacao.csv`.

**O que separa os quadrantes?**
O léxico isola Q2: 19 % de palavras negativas, contra 5 % em Q1 e Q4. O comprimento separa o arousal: Q1 tem
~265 palavras, Q3 e Q4 ~160. Juntos chegam aos quatro quadrantes, a valência com mais força, como os autores
do MERGE dizem das letras. Evidência: `reports/figures/10.1_letras_por_quadrante.png`.

**Porque é que o TF-IDF não está na matriz pré-calculada?**
Porque aprende dos dados: o vocabulário e o IDF vêm das letras de treino. Se fosse calculado em dev inteiro,
as músicas de validação teriam escolhido o vocabulário. Fica no pipeline (`LyricsText` → `TfidfVectorizer`),
ajustado em cada fold. São ~1600 colunas esparsas (com as stopwords, decisão 60): o kNN só o usa reduzido (11, 12).

**Que colunas de tags se podem usar, e como se codificam (10.5)?**
`Genres` e `Styles`. `Moods`/`MoodsAll`/`Themes` são a anotação de emoção (leakage, #9, #30) e os
`Appearances` são identificadores. Codificam-se como presença (0/1), uma coluna por tag com ≥ 5 músicas no
treino do fold (`TagEncoder`, no pipeline). O peso do AllMusic não entra: varia pouco e fica desalinhado
depois da imputação do género (44 músicas). Decisão #42.

**O `Heavy Metal` tem V = 0,60 com o quadrante. Não é tão suspeito como o `MoodsAll`?**
O tamanho é parecido, o mecanismo não. O `MoodsAll` é a própria anotação de onde o rótulo saiu. O género é
uma propriedade da música (o metal soa tenso): é o tipo de relação que o modelo deve aprender. O problema do
género é outro, e é da 16.4: uma música fora do catálogo não o tem.

**Tiraram as stopwords do TF-IDF. Testaram?**
Sim, e deixámos de as tirar (decisão 60). Mudámos só o `stop_words`, nos dois protocolos: manter as stopwords dá médias um
pouco maiores nas seis comparações, mas nenhuma diferença se separa do ruído; na forma que entra na 11 e na 12 (22 features +
SVD 22) é +0,008 ± 0,044. O mecanismo da 6.2.4 (a CV aleatória mais otimista sem stopwords) não aparece aqui: a distância
entre protocolos encolhe numa representação e cresce nas outras duas. Ficou `None` porque, sem diferença medida, tudo o resto
aponta para aí: as notas (6.2.3: o IDF torna a lista redundante), o aviso do scikit-learn sobre a lista `"english"`, e uma
escolha arbitrária a menos. Refazer a 11 não é custo: a decisão 44 já manda correr tudo no fim.

**Que modelo usaram para as letras (10.2)?**
O fornecido pelo professor: all-MiniLM-L6-v2 (sentence-transformers, commit `1110a243…`), congelado, 384 números
por letra. Não é escolhido por nós, por isso não fica preso à aplicação da 16. Foi extraído uma vez, na máquina do
Emerson (#51); a re-extração de 40 letras de dev bate com o CSV até 5,5·10⁻⁷.

**Para que foi treinado, e quão longe está da emoção (10.3)?**
Para medir semelhança de significado (cerca de mil milhões de pares de textos relacionados). Pesa a forma e o tema
mais do que a polaridade: *"I am happy"* fica mais perto de *"I am not happy"* (0,72) do que de *"I am sad"* (0,42).
Nenhuma dimensão é "a valência": 288 das 384 não se associam a nenhum eixo, e a melhor na valência tem ρ parcial
0,26, abaixo do nosso `negative_words` (0,39).

**O que espera o modelo, o que fizeram às letras, o que se perdeu (10.4)?**
No máximo 256 sub-palavras, sem maiúsculas. O extrator tira as linhas vazias, parte a letra pelas linhas em pedaços
e faz a média pesada pelo tamanho. 48 % das letras de dev passam do limite: com os pedaços não se perde texto, mas
perdem-se as maiúsculas, as estrofes e a ordem entre pedaços. Ler só o início mudaria pouco o vetor (cosseno 0,967,
contra 0,657 com a letra vizinha mais próxima) e nada no score (0,532 contra 0,537, não se separam), por isso
fica o modo do professor (#57).

**O MiniLM é melhor do que as vossas features?**
Não: empata. Só com as letras, no `evaluate`: as 22 + SVD 22 dão 0,546, o MiniLM 0,543 ± 0,046, as 22 features 0,509 e
o TF-IDF completo 0,490. O MiniLM ganha ao TF-IDF em todos os folds (+0,053 ± 0,017); às nossas não se separa (−0,003 ±
0,028 sobre as 22 + SVD 22, +0,034 ± 0,039 sobre as 22). As nossas chegam lá com 22 features com nome mais 22 componentes
da SVD (sem nome), contra 384 dimensões sem nome.

**Como garantiram que nada foi ajustado no teste (10.6)?**
Três famílias. As features engenheiradas não aprendem nada: uma letra calculada sozinha dá o mesmo que dentro da
matriz (verificado em 25 músicas). O MiniLM está congelado: é uma transformação *stateless* (notas, 13.5 e 13.8), o
mesmo ficheiro dá sempre o mesmo vetor (verificado em 40 letras), por isso extraiu-se tudo de uma vez, teste
incluído, e as linhas de teste só se leem na 14. O que aprende (TF-IDF, tags, imputer; depois escala, seleção, PCA,
LDA) é um transformador sklearn, ajustado só no treino de cada fold pelo `evaluate`. A associação com o alvo e as
comparações foram medidas só em dev.

---

## 10 — Capas (10c) (notebook 10c)

**Que features extraíram das capas, e porquê estas?**
27, em 3 dos 4 grupos de Machajdik & Hanbury (ref. [7]): cor (8: brilho, saturação, colorido, % escuro,
% cinzento, % quente), textura (15: 5 da GLCM e as 10 classes do LBP uniforme) e composição (4: densidade de
arestas, destaque do centro, assimetria). Descritores das notas, 6.4, e da Lecture 8. Evidência:
`reports/tables/10.1_capas_features.csv`, `ecac.covers.FEATURES`.

**Porque não o grupo "conteúdo" (caras, texto)?**
Exige um detetor (dependência e custo novos), e é o que a representação aprendida da 10.2 capta. O enunciado
pede 3 dos 4 grupos.

**As capas têm tamanhos diferentes. Como trataram isso?**
Lado menor a 256 px, proporção mantida (#49). A escala muda a textura: a mesma capa a 512 e a 256 px difere
0,41 desvios-padrão na textura e 0,02 na cor. Reduzir não deixa artefacto (1200 → 256 igual a 1200 → 600 → 256:
0,03 desvios), mas ampliar sim (1,24 desvios na textura), por isso nas 6 capas de dev com menos de 256 px a
textura fica em falta e a mediana do fold preenche-a, como o áudio nunca é reamostrado para cima (#48). Cortar
ou esticar só pesa nas 36 capas claramente não quadradas, e pouco (≤ 0,17 desvios). Evidência:
`10.1_capas_escala.csv`, `10.1_capas_caminho.csv`, `10.1_capas_forma.csv`.

**Os dados apoiam o eixo esperado?**
Quase nunca. Só 2 de 27 ficam associadas a um eixo (correlação parcial, Holm a 1 %, |ρ| ≥ 0,1; o método da #41):
`brightness_mean` com a valência (0,13), como esperado, e `glcm_correlation` com a valência (0,13), que não
esperávamos. Nenhuma das 11 de arousal. O maior ε² contra o quadrante é 0,040, contra 0,28 nas letras.
Evidência: `10.1_capas_associacao.csv`.

**Porque é que as capas dizem tão pouco?**
Duas razões plausíveis, a verificar na 12: a capa é do álbum, não da música (79 imagens repetidas em várias
músicas); e cor e textura não veem o que a capa mostra, que é o que um modelo pré-treinado capta (notas, 6.5).

**O que separam, então?**
Q2 dos outros três: capas mais escuras (mediana de brilho 0,41 contra 0,53–0,56) e com mais arestas (0,15
contra 0,11–0,12). Daí o sinal aparecer "na valência" sem separar Q3 de Q1. Hipótese para a 15: é o estilo
visual do género (metal, punk), e as capas repetem em parte as tags. Evidência:
`reports/figures/10.1_capas_por_quadrante.png`.

**Redundância?**
13 pares com |ρ| ≥ 0,8: textura e detalhe (`glcm_homogeneity`–`edge_density` −0,93), as classes do LBP (somam 1)
e brilho–escuridão. Trabalho para a 11.

**Que representação aprendida usaram para as capas, e porquê essa?**
O ResNet-50 com os pesos `IMAGENET1K_V2` do torchvision, sem a última camada: 2048 números por capa. É o modelo
fornecido pelo professor, congelado. Por não ser escolhido por nós, não fica preso à aplicação base da 16 (10.2).
Os vetores foram extraídos uma só vez, para todos os ficheiros, numa só máquina (#51). Evidência:
`ecac.pretrained`, `artifacts/features/pretrained/models_used.json`.

**Porque é que podem extrair os vetores do teste antes da 14?**
Porque o modelo está congelado: não vê rótulos nem outras capas, e o mesmo ficheiro dá sempre o mesmo vetor
(notas, 13.5: "stateless […] may be computed once for the whole dataset before any split"). Verificámos isso: a
re-extração de 40 capas bate com o CSV até 5·10⁻⁶. O que aprende (escala, imputação, seleção, PCA/LDA) fica dentro
do fold.

**Para que foi treinado, e quão longe está da emoção? (10.3)**
Para dizer que objeto está numa fotografia (1000 classes do ImageNet). Nas nossas capas, a rede vê sobretudo
`book jacket` (30 %) e `comic book` (14 %), e a 1.ª escolha tem probabilidade mediana 0,16: reconhece "uma capa",
não o que ela transmite. A classe que vê associa-se pouco ao quadrante (V de Cramér 0,11), e o padrão parece ser o
género (guitarras e chapéus de cowboy → Q3 em 64–69 %, contra 38 %), não a emoção. Hipótese a confirmar na 15.
Evidência: `10.3_capas_imagenet.csv`.

**O que espera o modelo, e o que se perdeu? (10.4)**
Espera RGB 224 × 224, normalizado com as médias do ImageNet. O extrator reduz o lado menor para 232 px e corta o
quadrado central. Perdas: a resolução (mediana de 6,7 pixels de origem por pixel de entrada), 6,8 % das margens em
todas as capas e até 53 % nas 43 capas mais alongadas, e a posição (o *average pooling* final diz que padrões há,
não onde estão; não medido). Evidência: `10.4_capas_entrada.csv`, `reports/figures/10.4_capas_corte.png`.

**Na 10.1 rejeitaram cortar a capa (#49). Porque aceitam o corte aqui?**
Porque o corte quase não mexe na vizinhança. Nas 43 capas mais cortadas, o vetor da capa inteira tem cosseno 0,95
com o do corte, contra 0,61 com a capa vizinha mais próxima. Só em 2 das 43 a capa inteira ficaria mais longe do
que a vizinha. Mudar o pré-processamento daria à rede imagens diferentes das do treino e obrigaria a 16 a
reproduzi-lo (#52). Na 10.1, as features não precisavam de um quadrado; aqui, a rede exige-o.

---

## 11 — Seleção e transformação (notebook 11)

**O que é o "conjunto engenheirado" onde fizeram a seleção?**
243 colunas em dev (#53): áudio 22, letras 22, capas 27, 4 numéricas dos metadados, as tags 0/1 e 22
componentes SVD do TF-IDF das letras. Tudo o que aprende (vocabulários, SVD, medianas, escala) está dentro do
pipeline (`ecac.selection.engineered_transformer`).

**Porque meteram o TF-IDF reduzido e não completo?**
Completo (~1600 colunas esparsas) perde para as 22 features das letras (0,490 contra 0,509, já com as stopwords, decisão 60): em tantas dimensões
quase vazias, as distâncias ficam parecidas. Reduzido a 22 componentes por SVD e posto ao lado das 22, sobe para
0,546 (+0,037 ± 0,041), a favor em 4 dos 5 folds. Não é conclusivo, mas a direção é consistente.

**Porque não padronizaram as tags?**
Porque uma tag rara padronizada valeria z ≈ 7 para quem a tem e dominaria a distância. Ficam 0/1: cada tag pesa
no máximo 1.

**A seleção da 11.1 foi feita em todo o dev. Isso não é fuga?**
Seria, se a usássemos para medir. A 11.1 só descreve o que cada método escolhe ("on the engineered features of the
training songs"). Os scores vêm da 11.2/11.3, com o seletor reajustado dentro de cada fold do `evaluate` (notas,
8.10: "anything chosen by looking at scores must be chosen inside the outer loop"). O teste não entra em nada.

**Os três métodos concordam? (11.1)**
Filtro e embedded sim: 11 das 16 em comum, contra 1,1 ao acaso. O wrapper concorda menos (6 de 16 com cada um),
mas muito acima do acaso. O filtro escolhe descritores de áudio redundantes entre si (14 de 36 pares com |ρ| ≥ 0,7);
o embedded espalha-se pelos blocos, porque a L1 fica com uma de cada grupo correlacionado (4 de 28); o wrapper junta
11 tags de estilos raros, que corrigem vizinhos. Sobrevivem aos três seis: `mfcc1_mean` (→ arousal) e `mfcc3_mean`
do áudio, `valence_mean` (→ valência) e duas componentes do TF-IDF das letras, e `Styles=Heavy Metal`.
**Se perguntarem porque mudou:** com a lista de stopwords (antes da #60) sobreviviam só `mfcc1_mean` e
`valence_mean`. Sem ela, as componentes do TF-IDF passam a medir outra coisa e os três métodos vão buscá-las. Foi o
Gonçalo que reparou que a 11 ainda era da versão antiga (#73), e voltámos a correr.
Evidência: `11.1_selecao_sobreposicao.csv`, `11.1_selecao_blocos.csv`.

**Porque escolheram este embedded (L1 com quantis) e não uma Random Forest?**
Por causa dos valores extremos, que ficaram (#29). Com `StandardScaler`, os extremos decidiriam a escala de cada
coluna, e a L1 cortaria colunas por isso; os quantis tiram-lhes a alavanca. A Random Forest é robusta, mas a
importância de impureza favorece as contínuas em relação às tags binárias (#55).

**O embedded usa uma regressão logística, não o kNN. Isso importa? (11.2)**
Importa para quais features escolhe (6 de 16 em comum com o wrapper, que usa o kNN, contra 11 com o filtro). Mas
dentro do fold nunca serve pior o kNN do que o filtro, e a 8 e a 32 fica à frente em 4 de 5 folds: o que o ajuda é
penalizar a redundância, não parecer-se com o kNN. O que o modelo linear não vê são interações, e é aí que o wrapper difere.

**Que método levaram para a 12, e quanto custaria o wrapper? (11.3)**
O embedded (#56): nunca fica abaixo do filtro dentro do fold, embora não se separe dele (a 8 e a 32, 4 de 5 folds a
favor), e a 32 colunas empata com as 243 (0,658 contra 0,660). Custa 8 s por ajuste nas engenheiradas e 70 s nas
aprendidas. O wrapper custaria ~0,3 h por linha nas engenheiradas e ~5 h nas aprendidas (estimado), com uma terceira CV encaixada. Na curva otimista passa as 243 colunas, o que é sinal de
se ajustar aos folds e não de ser melhor. Evidência: `11.3_selecao_knn.csv`.

**Qual é a diferença entre PCA e LDA? (11.4)**
O PCA procura as direções de maior variância e não sabe nada da classe. A LDA procura as direções que maximizam a
dispersão entre as médias das classes a dividir pela dispersão dentro das classes, e por isso precisa dos rótulos
(notas, 10.2 e 10.7). As duas aprendem coisas dos dados, por isso ficam dentro do pipeline.

**Quantas dimensões dá a LDA com quatro classes, e porquê? (11.4)**
No máximo 3 (C − 1). A matriz de dispersão entre classes é feita com as 4 médias das classes, centradas na média
geral. Essas 4 médias centradas somam zero (pesadas pelo tamanho das classes), por isso só 3 são independentes. O
scikit-learn recusa `n_components=4`, e a coluna LDA da 12 só existe a 3.

**O que é que a LDA, por usar os rótulos, exige do protocolo? (11.4)**
Ser ajustada só no treino de cada fold. Mostrámo-lo sem kNN, com o critério que a própria LDA maximiza (J, a
separação entre classes / dentro das classes). Nas aprendidas sem regularizar, J é 5,8 nas músicas em que a LDA foi
ajustada e 0,36 nas que ela não viu. Na figura `11.4_projecoes_2d.png`, as músicas do ajuste formam grupos limpos,
e as outras misturam-se. Ajustada fora do fold, a LDA pareceria quase perfeita. O PCA não vê os rótulos, mas também
aprende a média e as direções, por isso também vai para dentro (notas, 10.10). Evidência: `11.4_lda_ajuste_vs_fora.csv`.

**Porque usaram LDA com *shrinkage*? (#59)**
Porque nas aprendidas há 4480 colunas para ~717 músicas de treino, e a covariância dentro das classes é singular
(notas, 10.7: "has to be regularized"). O *shrinkage* de Ledoit–Wolf puxa-a para uma diagonal. Dentro do fold, a 3
dimensões, sobe de 0,644 para 0,709 nas aprendidas; nas engenheiradas quase não muda (0,710 → 0,712). Evidência:
`11.4_lda_solver.csv`.

**Com *shrinkage*, já se pode ajustar a LDA fora do fold?**
Não. O *shrinkage* melhora a separação nas músicas que a LDA não viu (J de 0,36 para 1,41 nas aprendidas), mas
nas músicas do ajuste o J sobe ainda mais (13,87): continua 9,9× maior do que fora. A LDA continua a decorar as
músicas em que é ajustada, por isso vai sempre para dentro do fold. Evidência: `11.4_lda_ajuste_vs_fora.csv`.

**Porque deram o mesmo peso a cada domínio nas aprendidas? (#58)**
Porque, padronizadas coluna a coluna, as capas (2048 colunas) pesavam cinco vezes mais do que as letras (384) só
por terem mais colunas: ficavam com 62 % do PCA, e as letras com 8 %. Com o mesmo peso por domínio, o kNN com todas
as colunas sobe de 0,506 para 0,554, a favor em 4 dos 5 folds. Evidência: `11.4_peso_blocos.csv`,
`11.4_peso_blocos_folds.csv`.

**E na linha "both", porque metade para cada família e não os quatro blocos iguais? (#58)**
Porque com os quatro blocos iguais as aprendidas ficavam com 3/4 da distância só por serem três domínios, e a
"both" ficava perto da "learned" à partida. A Exp. 3 compara famílias (engenheiradas, aprendidas, ambas), por isso
cada família fica com metade. Foi escolhido pelo desenho, não pelo score, e o score não o contraria: metade por
família dá 0,622 e os quatro blocos iguais 0,598, a favor em 5 de 5 folds, mas por pouco (+0,024). (Observação do Gonçalo na review do #65.)

**Porque é que as células "selected" não têm o peso por bloco? (#58)**
O peso serve para o PCA e a LDA, que combinam todas as colunas. Numa seleção de 3 a 32 colunas, com peso, uma coluna
das letras valia ~2,3× uma das capas na distância (√(2048/384)) só por vir de um domínio mais pequeno. Sem peso, cada
coluna escolhida fica padronizada sozinha. As colunas escolhidas são as mesmas nos dois casos, porque o embedded as
ordena depois de as passar a quantis. Padronizar de novo depois do seletor também resolvia, mas punha as tags 0/1 a
valer até ±7.

**E as 88 músicas de dev sem capa, nas aprendidas?**
O bloco das capas leva a mediana do fold, por isso essas músicas ficam parecidas umas com as outras nesse terço
da distância. Não é um sinal do alvo: a falta de capa não está associada ao quadrante (7–11 % em cada um; χ²
p = 0,65, V de Cramér 0,04). É ruído, não fuga. (Teste do Gonçalo no #65, repetido por nós.)

**Quanta variância guardam 32 componentes? (11.4)**
73 % nas engenheiradas e 32 % nas aprendidas. A análise paralela (cada coluna baralhada à parte como referência
sem estrutura) deixa 20 componentes acima do ruído nas engenheiradas e 112 nas aprendidas. Mas variância não é
informação sobre o quadrante (notas, 10.3): a LDA, que nem sequer procura variância, é a que tem melhor score na
11, só com 3 dimensões. Evidência: `11.4_pca_variancia.csv`, `11.4_variancia_explicada.png`.

**O que significa uma dimensão de um embedding? (11.5)**
Sozinha, nada: não tem nome, nem unidade, e a base é arbitrária (notas, 12.2 e 13.2). Mostrámo-lo rodando os
vetores com uma matriz ortogonal ao acaso, o que não muda nenhuma distância. O kNN com todas as coordenadas e o PCA
dão exatamente o mesmo. O filtro escolhe 16 coordenadas completamente diferentes (0 em comum), com praticamente o
mesmo score. Nem nas capas, onde a ReLU privilegia a base, as coordenadas originais foram melhores do que direções
ao acaso. Evidência: `11.5_rotacao.csv`.

**E o que se segue para selecionar entre elas? (11.5)**
Que selecionar coordenadas de um embedding é escolher eixos arbitrários: o resultado depende da base, não se
interpreta, e cada coordenada sozinha vale pouco. Nas letras, 16 coordenadas escolhidas dão 0,476, todas dão 0,543,
e o PCA a 16 dá 0,556, porque cada componente combina todas as coordenadas. A expectativa para a 12 é a
transformação ganhar à seleção nas aprendidas.

**O que acontece às distâncias quando a dimensão cresce, com ~700 músicas? (11.6)**
Perdem contraste: a distância ao vizinho mais próximo aproxima-se da distância ao mais distante (notas, 10.1). Em
ruído, a razão vai de 0,02 com 2 dimensões a 0,93 com 3179. Nos nossos dados é mais suave (0,39 com as aprendidas
todas), porque os dados vivem perto de estruturas de dimensão menor. Mas a fração de vizinhos do mesmo quadrante
deixa de subir a partir de ~1000 colunas aprendidas e desce com todas. Evidência: `11.6_concentracao.png`.

**Então porque é que nenhuma representação se compara na dimensão nativa? (11.6)**
Porque as dimensões nativas são 243, 4480 e 4723, e comparar assim mistura a representação com a dimensão. As
aprendidas seriam penalizadas por terem mais colunas, não por serem piores (0,554 com todas, 0,709 reduzidas a 3
por LDA). Com d > n também nada se estima bem. Na mesma dimensão, a diferença que sobra é a da representação ou do
tratamento, que é o que as Exp. 3 e 4 leem.

---

## 12 — Representação contra tratamento (notebook 12)

**O que é uma "célula" da grelha, e porque são 27?**
Uma condição: uma linha (engenheiradas, aprendidas, ambas), um tratamento (selected, PCA, LDA) e uma dimensão.
Com 4 dimensões (3, 8, 16, 32) e a LDA só a 3 ("its column is filled at three only"): 3 × (4 + 4 + 1) = 27. Todas
correm no mesmo `evaluate`, nos mesmos 5 folds artist-disjoint, por isso comparam-se fold a fold.

**Como decidem que uma célula ganha a outra?**
Pela diferença fold a fold (`paired_difference`): separa-se se o sinal é o mesmo nos 5 folds; 4 de 5 é uma
direção; 3 ou menos é empate. Com 5 folds não há poder para um teste. É a ressalva do Martim na #47: dentro da
variação entre folds, diz-se que não se separam em vez de escolher a maior.

**Que representação ganha? Muda com o tratamento? (12.1)**
Muda. Sob LDA as três empatam (ambas − engenheiradas +0,006 ± 0,079, 2 de 5). Sob PCA, as que têm vetores
aprendidos ganham às engenheiradas em 5 de 5 a 3, 8 e 16 dimensões. Sob selected, nada se separa. Evidência:
`12.1_linhas.csv`, `12.1_lda.csv`.

**O melhor tratamento depende da representação? (12.2)**
Não: a LDA a 3 ganha ao PCA a 3 em 5 de 5 nas três linhas, e a melhor LDA ganha à melhor célula sem rótulos
(ambas × selected × 32) por +0,034, em 5 de 5. Podia depender: uma dimensão de um vetor aprendido não significa
nada sozinha e o sinal está espalhado (11.5), o que favorece transformar; cada engenheirada mede uma coisa, o que
favorece selecionar. A direção prevista aparece nas aprendidas, mas fraca, e entre selected e PCA nada se separa.
A LDA ganha em todas porque usa o rótulo: 3 dimensões onde as classes estão afastadas valem mais para o kNN do que
32 escolhidas sem rótulo (11.6). Evidência: `12.2_tratamentos.csv`.

**Em que dimensão estabiliza o score? (12.3)**
A LDA só existe a 3. O PCA estabiliza por volta de 8. O selected ainda sobe aos 32 (32 contra 16: 5 de 5 nas
engenheiradas, 4 de 5 nas outras). Evidência: `12.3_score_dimensao.png`, `12.3_dimensao.csv`.

**Juntar duas representações deixa a maior dominar. Como juntaram e como o evitaram? (12.4)**
Lado a lado, com metade da distância para cada família (#58): no PCA, a variância total de cada uma é a mesma.
Sem peso, as capas (2048 colunas) ficariam com 56–60 % do PCA. Mas o peso não equilibra tudo: as engenheiradas,
correlacionadas entre si, ficam com 75–80 % das primeiras componentes. Não o corrigimos depois de ver a grelha
(#64). Nas células selected, que não levam peso, o embedded da "both" escolhe só colunas do PANNs até 8 dimensões.
Por isso ambas e aprendidas dão o mesmo aí. Evidência: `12.4_pca_blocos.csv`, `12.4_selected_blocos.csv`.

**Que distância serve cada representação? (12.5)**
Não aparece uma distância própria de cada representação. O padrão vem do tratamento: depois do PCA, a grelha
escolhe euclidiana em 43 de 60 folds; no selected, metade e metade (manhattan em 12 de 20 nas engenheiradas, que
têm valores extremos). O peso `distance` é escolhido em 110 de 135. Evidência: `12.5_hiperparametros.csv`.

**Que domínio transporta o sinal? (12.6)**
Em ambas × LDA, o áudio: sozinho dá 0,678 contra 0,718 com tudo, abaixo em 4 de 5 (não se separa), e passa as
letras (0,594) em 5 de 5. As capas sozinhas ficam muito atrás (0,382). Nas engenheiradas, nenhum domínio chega
sozinho (todos abaixo em 5 de 5), e as letras (0,595) e os metadados (0,550) empatam. Repetimos as duas células
porque empatam (#65). Evidência: `12.6_dominios_comparacao.csv`.

**Como mediram o custo, e a que preço a opção barata ainda compensa? (12.7)**
À parte da grelha (#66): um ajuste no treino de um fold, sem cache e sem a procura de hiperparâmetros, mais a
extração por música. O tempo da grelha depende do estado da cache: ambas × PCA × 16 levou 3110 s na grelha e o
ajuste leva menos de 2 s. Engenheiradas × LDA ajusta em menos de 1 s, ambas × LDA em 20–25 s, e a extração aprendida soma cerca de
1,35 s por música. Como ambas não se separa das engenheiradas, a opção barata compensa a qualquer preço: não há
ganho a pagar. Evidência: `12.7_custo.csv`, `12.7_extracao.csv`, `12.7_custo_score.png`.

**Que célula levaram para o pipeline final, e porque não a de maior média?**
Engenheiradas × LDA × 3 (#67). A regra: a maior média, a não ser que uma mais simples não se separe dela. Vem da
ressalva do Martim na #47, escrita antes da grelha: dizer que não se separam em vez de escolher a maior. Ambas × LDA
× 3 tem mais 0,006, a favor em 2 de 5: empatam. Fica a mais simples, sem modelos pré-treinados e dezenas de vezes
mais rápida a ajustar (menos de 1 s contra 20–25 s).

**A regra foi fixada antes de verem a grelha?**
Foi proposta no plano da 12, que aprovei a 25/11 antes de a grelha correr, mas não ficou escrita no repositório antes
dos resultados (entra no mesmo commit que as leituras), e a ordem concreta (linha, depois tempo de ajuste) só foi
escrita em código depois. Por isso não o afirmamos no relatório (review do Gonçalo no #73). O que estava escrito
antes é a ressalva da #47. A ordem defende-se pelo que vale: as engenheiradas não precisam de modelos pré-treinados,
poupam cerca de 1,35 s de extração por música e têm nome e eixo, o que serve a interpretação da 15. E a regra não
teve de escolher nada difícil: entre as engenheiradas empatadas, a LDA é a mais barata e também a de maior média.

**Mas o desvio das engenheiradas é mais do dobro (0,072 contra 0,030). Isso não pesa?**
Vimo-lo, e testámo-lo: com 5 folds, o teste de Pitman–Morgan (duas variâncias emparelhadas) dá p = 0,19, não se
distinguem. Trocar para ambas por causa do desvio seria mudar o critério depois de ver os números. O que o desvio
esconde está no recall: as engenheiradas acertam mais em Q3 (0,868 contra 0,792) e muito menos em Q4 (0,231 contra
0,366). É a mesma confusão Q4/Q3 da 13.2, e passa à 13. Evidência: `12_celula_final_recall.csv`.

**O que entra na tabela da 14.1 vindo da 12?**
Duas linhas, como o enunciado pede: a melhor linha contra a seguinte (ambas × LDA contra engenheiradas × LDA; fica
a mais simples) e a melhor coluna contra a seguinte (LDA contra selected; fica a LDA, 5 de 5), com os
hiperparâmetros de cada fold. Evidência: `12_para_14.1.csv`.

---

## 13 — Balanceamento de classes (notebook 13, Exp. 5)

Na célula final da 12 (engenheiradas → LDA a 3 → kNN, decisão 67).

**Quais são as quatro condições?**
Sem tratamento; SMOTE dentro do fold, antes da LDA (decisão 68); o `PriorKNN` (o outro remédio, decisão 61); e o
teto, com as 881 músicas Q2 e Q4 repostas do `merge_original/` só no treino (decisão 62). Todas no mesmo `evaluate`,
nos mesmos folds. Há duas linhas de diagnóstico: o teto com o `PriorKNN` e o SMOTE depois da LDA.

**Porque é que o SMOTE vem antes da LDA?**
Porque o teto põe as músicas repostas nos dados de treino, e elas passam pela LDA. Para medir que parte da distância
ao teto o SMOTE recupera, ele tem de agir no mesmo sítio. Depois da LDA só mudava os votos, como o `PriorKNN`. Antes,
muda também a LDA: com as classes equilibradas, a LDA pesa mais as direções que separam o Q4 (num fold, as vizinhas Q4
de uma música Q4 passam de 21 % para 29 %). As duas posições não se separam (+0,009, 3 de 5), por isso a escolha vem do
mecanismo, não do score. O preço: as sintéticas encolhem a variância do Q4, e a LDA vê-o mais compacto do que é.

**Que fração da distância ao teto recupera cada remédio (13.1)?**
No macro F1, a pergunta não tem resposta: o teto fica ao nível do sem tratamento (0,708 contra 0,712), e os remédios
sobem um pouco sem se separar (SMOTE +0,022, 3 de 5; `PriorKNN` +0,023, 4 de 5). Lê-se no F1 de cada classe rara (o
recall engana, porque sobe só por se prever mais a classe; decisão 63): no Q4, o SMOTE recupera 96 % da distância ao
teto e o `PriorKNN` 86 %; no Q2, o teto fica abaixo do sem tratamento e não há fração. Os dois pagam no Q1 e no Q3.

**Porque é que o "teto" não fica acima do sem tratamento?**
Porque as proporções mudam e a avaliação não: com as repostas, o treino tem mais Q2 e Q4 do que Q1 e Q3, e o kNN prevê
essas classes demasiadas vezes (o recall do Q3 cai de 0,87 para 0,65). E, com a LDA, as repostas não trazem o que
falta: com os votos corrigidos, valem −0,002 (2 de 5). No conjunto provisório, sem a LDA, valiam +0,050 em 5 de 5. Duas
hipóteses, nenhuma testada: (1) a sobreposição do Q4 vem da representação, e mais exemplos não a desfazem (recall do Q4
0,71, precisão 0,34); (2) a LDA segue as repostas, que não têm danos nem imputação e são mais de metade do treino em que
é ajustada, e as direções servem a distribuição delas e não a da validação (o reverso do "teto otimista" da decisão 62;
hipótese do Emerson). Separava-as ajustar a LDA só nas músicas de dev, com as repostas só como vizinhas.

**O Q2 e o Q4 são igualmente raros. Porque não se comportam da mesma maneira (13.2)?**
O Q2 está separado: 79 % das 15 vizinhas de uma música Q2 são Q2 (com 12 % de dev), e os remédios sobem-lhe o recall
para 0,91–0,94 com a precisão em 0,78–0,81. O Q4 sobrepõe-se ao Q3 e ao Q1: só 28 % das vizinhas são Q4, 48 % são Q3 e
24 % Q1; sem tratamento, 51 % das músicas Q4 vão para Q3 e 26 % para Q1. Os remédios sobem o recall do Q4 de 0,23 para
cerca de 0,51, mas a precisão fica em 0,38–0,42: só trocam erros de lado.

**O SMOTE também usa vizinhos. O que é que isso implica para o kNN (13.3)?**
Cada sintética é uma combinação de duas vizinhas que o kNN já tinha: não acrescenta informação, muda os votos (e,
antes da LDA, o espaço). As sintéticas são 37 % do treino, mas concentram-se nas classes raras: 50 % das vizinhas de
uma música Q2 de validação e 40 % das de uma Q4, só 6–14 % das de uma Q1 ou Q3. A grelha escolhe k entre 11 e 23, por
isso uma sintética é um voto entre muitos. O `PriorKNN` faz a mesma correção sem fabricar músicas, e dá o mesmo macro
F1 (0,734).

**No conjunto provisório o SMOTE levava a grelha a k = 1. Porque já não?**
Sem a LDA, em ~220 colunas, as sintéticas eram 60–80 % das vizinhas de todas as músicas, e o vizinho mais próximo era
muitas vezes uma música que não existe. Na LDA (3 dimensões onde as classes se afastam), a grelha escolhe k entre 11 e
23 com o SMOTE (5 a 29 sem ele). A explicação provável, que não medimos: aí os vizinhos próximos já são quase todos da mesma classe,
e votar com mais vizinhos tira ruído sem misturar classes.

**Como demonstraram que reamostrar no sítio errado inflaciona o resultado (13.4)?**
Com a mesma matriz e o mesmo protocolo, o SMOTE antes da CV dá 0,791 e dentro do fold 0,758 (+0,033) na célula final;
sem a LDA, 0,737 contra 0,591 (+0,145). O erro é o mesmo; o tamanho muda com duas coisas, que separámos fixando o k
(diagnóstico pedido pelo Emerson no #74):
- **a fuga pelo segmento segue o k.** Só nas músicas reais, a versão errada ganha +0,028 com k = 1, com e sem a LDA: cada
  sintética nasce de duas músicas reais, e a outra ponta do segmento, no treino, decide sozinha. Com k grande, é um voto
  entre muitos e a fuga desaparece;
- **validar em sintéticas segue o espaço, não o k:** acertam-se 96–98 % delas sem a LDA (com k = 1 ou 15) e 78–81 % com
  ela. A explicação provável (não medida): em ~220 colunas as sintéticas de uma classe ficam juntas; na LDA as classes
  sobrepõem-se.

**Disseram primeiro que "o tamanho depende do k". Estava certo?**
Só em parte, e corrigimos. A primeira versão explicava os 98 % de acerto nas sintéticas com o k = 1; o teste com o k fixo
mostrou que esse acerto vem do espaço (96 % sem a LDA mesmo com k = 15). O que segue o k é a fuga pelo segmento nas
músicas reais.

**Porque é que o SMOTE "certo" da 13.4 (0,758) dá mais do que a condição SMOTE (0,734)?**
Porque na 13.4 as engenheiradas são pré-calculadas no dev inteiro, para as duas versões diferirem só no SMOTE. Essa
matriz já tem a escala, o vocabulário e as tags ajustados com a validação: é outra fuga, do mesmo tipo, e vale +0,024.
Como as duas versões a partilham, anula-se na diferença.

**Como garantiram que as repostas não traziam fuga?**
Só entram no treino, nunca na validação, e só quando nenhum grupo de dev a que estão ligadas (artista, gravação,
canção, capa) está na validação, também na CV interna (`evaluate(extra=)`, #69, com testes). Saíram as 10 que eram
versões de músicas de teste (decisão 14). Do `merge_original/` só se leram essas linhas, nunca os valores originais
das músicas que já estavam no dataset.

---

## 14 — Modelo final e teste (notebook 14)

Pipeline final: engenheiradas → LDA a 3 → kNN (#67), sem remédio da 13 (#70). Teste: macro F1 **0,758**
[0,708; 0,804], accuracy 0,829, numa só medição das 409.

**Quantas vezes tocaram no teste?**
Uma, para o modelo final: `gs.best_estimator_.predict(X_test)`, na célula da 14.2, que é onde `y_test` é
definido pela primeira vez no notebook. Depois disso nada no pipeline mudou — mudar seria escolher a olhar
para o teste, e o enunciado diz que isso anula a secção. As contas da 14.3 a 14.7 são leituras **das mesmas
previsões** (guardadas em `artifacts/14_previsoes_teste.csv`). A 14.6 pontua lá uma segunda coisa, a baseline
da 7 (#72), porque a pergunta pede essa comparação; também uma só vez.

**O teste deu 0,758 e a validação 0,712. Não deviam ter dado ao contrário?**
Sim, se só houvesse a maldição do vencedor — escolher a melhor de muitas condições infla a validação, e o
teste devia cair. Há três outras forças, e a que medimos é a dos artistas: **55 % das músicas de teste têm o
artista no treino** (a partição de teste não foi construída por artista; o nosso protocolo proíbe-o de
propósito). Nessas o macro F1 é 0,786; nas outras 0,724 — e 0,724 é o que a CV artist-disjoint previa
(0,712). O protocolo da #47 acertou no caso que a 16 vai enfrentar. A quarta força, não pedida pelo
enunciado: o modelo final treina em 896 músicas e cada fold treinava em ~717.

**Mediram a diferença, ou leram dois intervalos que se sobrepõem?**
Medimos a diferença, e **ela não se distingue de zero**: +0,062 com 95 % [−0,034; 0,155], por *bootstrap*
independente dos dois subconjuntos (`14.4_diferenca.csv`). A direção está observada em 89 % das
reamostragens, mas o intervalo contém zero, logo a frase honesta é "a direção observada é esta", e não "os
artistas partilhados dominam" — que foi o que escrevi primeiro. Com 225 e 184 músicas, e com o lado dos
artistas vistos a ter menos Q2 (22 contra 34), não dá para mais. Apanhou-o o Emerson na revisão do #82, e é
o mesmo erro de leitura que o Gonçalo me apontou na 14.7: ler intervalos lado a lado em vez do intervalo da
quantidade sobre a qual se quer afirmar algo. Pela ligação completa da CV dá o mesmo (+0,062, [−0,035;
0,158]), o que também diz que não é a capa nem os covers.

**Como é que sabem que o efeito dos artistas não é só a capa ou os covers?**
Repetimos a conta com a ligação completa da CV (artista ∪ gravação ∪ canção ∪ capa) e deu exactamente o
mesmo: as mesmas 225 músicas. Nenhuma música de teste entra por capa ou cover sem já entrar pelo artista —
o que a #31 suspeitava e nunca tinha sido medido.

**Porque é que o intervalo é de bootstrap e não o ± dos folds?**
Porque no teste há uma medição de um modelo (#71). O ± da validação mede a variação entre folds; o do teste
responde a "se fossem outras 409 músicas". E como as 409 não são independentes (72 grupos com mais de uma
música), corremos também o bootstrap por grupo: 0,097 de largura contra 0,096. A dependência existe e não
chega para mexer no intervalo, porque 192 dos 264 grupos têm uma só música.

**O `PriorKNN` subiu +0,023 com 4 de 5 folds. Pela vossa regra, isso é um efeito. Porque não foi para o
modelo final?**
Porque 4 de 5 não é um efeito, é uma **direção**. A regra que a 12 fixou e a #67 aplicou tem três patamares:
5 de 5 separa-se, 4 de 5 é uma direção, ≤ 3 é empate; e quando não há separação fica a condição **mais
simples**. Foi assim que caiu a célula «ambas × LDA × 3», que tinha a média mais alta (+0,006) com 2 de 5 —
e o `PriorKNN`, a 4 de 5, cai pela mesma razão, não por uma razão inventada para ele. A 13 leu o efeito onde
ele é grande, no F1 das classes raras (#63). E o teste mostra que a questão nunca seria decidida aqui: o
intervalo do F1 do Q4, [0,235; 0,538], contém os três valores.

**Então os testes múltiplos não entram aqui?**
Não, e é uma correção do Gonçalo na revisão do #82. A minha primeira versão fundava a #70 nos testes
múltiplos ("na 13 comparavam-se seis entradas, onde passar por acaso tem probabilidade 6/32"). Três
problemas: o número estava errado (a probabilidade de **ao menos uma** de seis passar é 1 − (26/32)⁶ ≈ 0,71,
não 6/32 — apanhou-o o Emerson); os candidatos ao modelo final eram **dois**, não seis, porque o teto está
barrado pela regra 6 e as outras linhas são diagnósticos; e, pior do que os números, o argumento dava a
entender que **com duas condições 4 de 5 bastaria** — o que contradiz a 12, onde 4 de 5 nunca separou nada.
O argumento dos testes múltiplos continua certo e necessário, mas no sítio onde há muitas entradas: a 15.1.

**O k passou de 9 na CV aninhada para 21 no modelo final. Isso não é instabilidade?**
Duas correções antes da resposta, as duas do Emerson na revisão do #82. **"De 9" é só o primeiro fold:** a CV
aninhada escolheu 9/19/5/25/29, um k por fold. E **os dois números não se comparam como parecem**: na 14.2 a
`GridSearchCV` escolhe *uma* vez sobre os 5 folds do protocolo, e em cada um deles o kNN ajusta em ~717
músicas (4/5 das 896); na CV aninhada cada escolha era feita dentro de um fold, logo em ~574 (4/5 das 717).
As 896 são o **reajuste final**, que não participa na escolha.

Dito isso, é o treino a crescer: o argumento "mais dados, mais vizinhos" é **717 contra 574**, e não 896
contra 717. E a curva da 14.6 mostra que é indiferente:
entre k = 5 e k = 31 o score em dev anda entre 0,70 e 0,73. Na baseline da 7 a curva desce com o k e o melhor
é k = 1 — sem representação, o único sinal está no vizinho mais próximo (é a 7.4 em imagem).

**Como é que sabem que os números da 12 e da 14 se podem comparar, se correram em máquinas diferentes?**
Não assumimos: repetimos a CV aninhada da célula final nesta máquina antes de tocar no teste e deu
**igual aos três decimais nos cinco folds** (0,606 / 0,721 / 0,796 / 0,684 / 0,752). A #44 existe porque na
4.2.3 o mesmo código deu números diferentes entre Windows e macOS; aqui não dá, e ficou provado em vez de
suposto.

**A comparação com os 81,74 % do artigo é legítima?**
Não, e as outras duas comparações da 14.6 são-no pela razão que a esta falta: mudam uma coisa de cada vez.
Contra o publicado mudam quatro ao mesmo tempo — os dados (a nossa versão está danificada e tem o Q2 e o Q4
a 25 %), a partição (o nosso teste são 31 % do dataset, o deles 15 %), o classificador (kNN fixo contra rede
neuronal) e possivelmente a métrica (não se sabe se o F1 é macro). Os rótulos é que são os mesmos — ambos
medimos contra a anotação do MERGE —, e é por isso que "comparamos os dois com o correcto" não basta: um
score é modelo × músicas × métrica. Seria legítima se tivéssemos as previsões deles para estas 409 músicas,
ou o nosso pipeline na partição 70-15-15 com os dados intactos.

**Qual é o par confundido, e uma pessoa confundiria o mesmo?**
Q3↔Q4: 28 erros, 18 deles Q4→Q3 (44 % das músicas Q4). Os dois quadrantes partilham o arousal baixo e
diferem só na valência. Dos 70 erros, **34 trocam só a valência** e 14 só o arousal: o modelo ouve a energia
e não o humor, o que bate com as features (tempo, RMS, taxa de ataques medem arousal). Os autores do MERGE
reportam o mesmo desequilíbrio entre modalidades — letras para a valência, áudio para o arousal (enunciado,
p. 2). Mas há um limite: testámos se as músicas erradas são as ambíguas e **não são** — as 28 erradas do par
Q3↔Q4, que é o par da pergunta, estão tão longe da fronteira da valência (0,210) como as acertadas (0,233).
O erro é da representação, não da anotação.

**34 de 70 é muito, ou é o que o acaso daria?**
Destaca-se, mas o referencial é grosseiro e convém dizê-lo. Cada erro tem três destinos possíveis — trocar a
valência, o arousal, ou os dois —, logo se fossem igualmente prováveis esperavam-se ~23 de cada: observámos
**34 na valência (1,46×), 22 nos dois (0,94×) e 14 no arousal (0,60×)** (`14.5_tipos_erro.csv`). A assimetria
é do tamanho que o argumento precisa. O que não faço é um teste: o referencial supõe os três destinos
igualmente prováveis e a matriz de confusão não é uniforme — as classes têm tamanhos muito diferentes, o que
já torna alguns destinos mais prováveis do que outros. Serve para dizer que 34 não é o que o acaso daria,
não para pôr um *p* ao lado. Pedido do Emerson na revisão do #82.

**O que é que 41 músicas no Q4 deixam concluir?**
Uma coisa: o Q4 é a pior classe (abaixo das outras em 100 % das 10 000 reamostragens). Mais nada: o intervalo
do seu F1 é [0,235; 0,538], quatro vezes mais largo do que o do Q1 (0,075), e uma única música vale 2,4
pontos de recall. É o fecho honesto da #70 — o teste não confirma nem desmente a escolha de não tratar o
desequilíbrio.

**Porque é que a tabela da 14.1 põe A e B assim, e porque é que a coluna "mantida" diz tantas vezes B?**
A é sempre a condição de média mais alta e B a que se lhe compara. Em quatro das sete leituras ficámos com a
de média mais baixa, e é isso que a tabela mostra de uma vez: o critério (#47) existia antes dos números.

---

## 15 — Interpretação (notebook 15)

Com o pipeline final (engenheiradas → LDA a 3 → kNN, decisão 67; nenhum remédio da 13), lido nos folds de dev.

**Que modelo interpretaram, se a 14 ainda não estava feita?**
O pipeline final: a estrutura já estava decidida (a célula da 12, sem remédio da 13, porque nenhum se separou). A 14 só
lhe escolhe os hiperparâmetros e o avalia no teste. Na 15, como em toda a CV, os hiperparâmetros são os de cada fold. O
macro F1 é o da 12: 0,712 ± 0,072.

**Que método usaram para ver que features o modelo usa (15.1)? Porque é "model-agnostic"?**
Importância por permutação, dentro da CV: em cada fold, com o modelo ajustado no treino, baralha-se uma entrada só nas
músicas de validação (10 vezes) e mede-se quanto cai o macro F1. Não olha para dentro do modelo: só para o que acontece
às previsões quando uma entrada deixa de ter relação com a música. Baralha-se a entrada antes de qualquer
transformação, e aqui isso importa: a LDA mistura todas as colunas em 3 direções, e só assim se sabe o que cada feature
pesa no fim.

**Porque não calcularam a importância no teste, ou no dev inteiro?**
O teste não se usa antes da 14 (regra 1), e o modelo final mede-se nele uma vez só. No dev inteiro, o modelo seria
avaliado nas músicas em que foi ajustado, e tudo pareceria importante. Na validação de cada fold, a importância é a de
músicas que o modelo não viu.

**O que usa o modelo?**
O áudio (baralhar o bloco custa 0,230 de macro F1, nos 5 folds), as letras (0,091; o TF-IDF 0,045, também nos 5) e, como
direção, o `Styles` (0,026, 4 de 5), que se lê por estar apoiado na 3.3 (a coluna dos metadados mais associada ao
quadrante), não pela contagem. O `Genres` (0,014) cai só em 3 de 5, um empate pela regra, e não se lê. Das capas (0,003) e dos metadados numéricos (−0,010) o modelo não depende. (Dizer que "a LDA não
lhes dá peso" seria uma inferência; o que se mediu é isto.) Nenhuma entrada sozinha passa de 0,045, e nenhuma do áudio passa de 0,011: repetem-se, e a LDA junta-as.

**Qual é o ruído do método?**
As permutações quase não acrescentam ruído: o texto da letra, medido duas vezes (como bloco e como entrada), dá 0,045 e
0,045, e o erro da média das 10 repetições é ~0,003. O que limita a leitura é a variação entre folds: logo abaixo do topo,
o desvio é maior do que a queda (`negative_words` 0,011 ± 0,028). Por isso uma entrada só se lê quando cai em pelo menos
4 dos 5 folds, a regra da #47 (5 de 5 separa-se, 4 de 5 é uma direção): são 15 de 78, e só 3 caem nos 5. A primeira
versão usava um corte fixo de 0,01; o Emerson notou que não tinha justificação, porque o limite é a variação entre folds.

**Então as 15 entradas são as que o modelo usa?**
Não se pode dizer: a lista é exploratória. Aqui a regra filtra 78 entradas. Se nenhuma importasse, cada fold seria uma
moeda ao ar, e ≥ 4 de 5 aconteceria por acaso com probabilidade 6/32: em ~15 das 78, e 5 de 5 em 78/32 ≈ 2,4. Passaram
15 e 3, o que o acaso daria. Exigir também a queda média positiva não ajuda: com 4 de 5 folds a favor, vem quase de
graça (Martim, #80). O que se sustenta: o nível de bloco (áudio, letras e TF-IDF em 5 de 5; entre 7 blocos, o acaso daria
5 de 5 em 7/32 ≈ 0,2) e o sentido onde coincide com a 10.1, que é evidência independente (associação com a valência e o
arousal verdadeiros, sem o modelo). As 3 features das capas na lista, sem sentido e com o bloco a cair só em 2 de 5, são
das que podem ter passado por acaso. O `Styles` também é uma das 78: lê-se como direção por ter apoio na 3.3, não pelos
4 de 5. Apontou-o o Emerson na revisão do #80.

**E o sentido dos efeitos?**
É o ρ de Spearman entre o valor da feature e o lado de cada eixo que o modelo previu, nas músicas de validação. Mede a
associação com as previsões, não o que o modelo faz com a feature: o `mfcc1_mean` tem ρ 0,68 com o arousal previsto e
importância de 0,007, a cair só em 3 de 5 folds. Por isso só se lê nas 15 entradas que caem em pelo menos 4, e é a
coincidência com a 10.1, não a contagem, que sustenta a leitura: as letras falam da valência
(`negative_words` ρ −0,48, `valence_mean` 0,45) e o áudio do arousal (um som mais harmónico leva a prever arousal
baixo, `harmonic_ratio` −0,69).

**Como escolheram as quatro músicas da 15.2?**
Por uma regra fixa, para não escolher as que dão jeito: a mais confiante em cada um de quatro casos (Q2 certa, Q1 certa,
Q4 prevista Q3, outro erro). Como muitas têm confiança 1 (todas as vizinhas da mesma classe), o empate desfaz-se pelo id.

**Como sabem em que é que uma música se parece com as vizinhas, se o kNN as procura no espaço da LDA?**
As vizinhas são as do kNN, no espaço da LDA. Para saber em que features se parecem, mede-se por bloco, nas colunas de
antes da LDA, a razão entre a distância às vizinhas e a distância média a todas as músicas de treino. Abaixo de 1, é
nesse bloco que se parecem mais do que com uma música qualquer. A primeira versão usava a fração da distância total que
vinha de cada bloco, e lia-se ao contrário: um bloco com uma grande fração é onde as vizinhas são *diferentes*, e a
fração cresce com o número de colunas do bloco (o Emerson apanhou-o na revisão do #72). A razão não depende disso.

**O que explicam as vizinhas?**
- **Serial Killer, Vio-Lence (Q2, certa):** vizinhas de thrash, death metal e hardcore, próximas no áudio (0,48) e nas
  letras (0,77), não nas tags (1,24). No Q2, o som e as palavras chegam.
- **Feels Just Like It Should, Jamiroquai (Q1, certa):** vizinhas de pop, rock e soul, próximas em tudo um pouco
  (0,71–0,85): uma vizinhança difusa numa classe grande.
- **It Had to Be You, Ella Fitzgerald (Q4 → Q3):** vizinhas Q3 (Radiohead, Joni Mitchell, Bob Dylan…), próximas
  sobretudo nas letras (0,52).
- **You're Too Lovely to Last, Billie Holiday (Q3 → Q4):** o erro ao contrário, vizinhas Q4 de jazz e música calma,
  próximas nas letras e no áudio (0,57–0,63).

Os dois erros são a fronteira Q3/Q4 da 13.2, atravessada nos dois sentidos. Nenhuma vizinha é do mesmo artista.

**Há sentinelas de ano que escaparam à limpeza. Mudam o modelo?**
Não. As 3 músicas de dev com `ActualYear` = 1900 (#38), previstas pelo modelo do seu fold com o ano em falta (o imputer
preenche-o como a qualquer falta): nenhuma muda de quadrante, e a confiança até sobe em duas. Mas as vizinhas mudam
(mantêm-se 9 de 29, 13 de 19 e 7 de 9): o ano mexe na vizinhança no espaço da LDA, só não muda a classe. Os metadados
numéricos não contam para a previsão (15.1), mas não são invisíveis. (Com o modelo provisório, uma delas, a Billie Holiday de «Can't Help
Lovin' Dat Man», era uma das músicas da 15.2; o teste passou a ser feito nas 3, por regra.)

**O modelo concorda com a secção 3 (15.3)?**
No `Styles` sim, nos anos não. As tags são as colunas que ficaram mais associadas ao quadrante na 3.3 (`Styles` 0,28,
`Genres` 0,26). O `Styles` cai em 4 de 5 folds (uma direção); o `Genres` em 3 de 5, um empate pela regra, e não se lê. Os anos tinham 0,13–0,15 na 3.3, e o modelo não depende deles: baralhar o `Year` e o
`ActualYear` não faz cair o macro F1 em nenhum dos 5 folds, até o melhora ligeiramente (−0,006). Não resumimos isto num
ρ entre o efeito e a queda: abaixo das tags, a ordem das quedas está dentro da variação entre folds e não se lê. A explicação provável, que não testámos: o que os anos diziam (a época, o género) já vem nas
tags e no áudio.

**E fuga ainda presente?**
Nenhuma coluna de fuga entra (decisão 9). Procurámos por outro caminho: a entrada mais associada à `Relevance` é o
`valence_mean` (ρ 0,27), mas a `Relevance` segue a valência (0,54 na 3.3) e o léxico de Warriner é independente do
AllMusic; é a valência verdadeira que os liga. Nenhuma tag de `Genres`/`Styles` tem o nome de uma tag de humor.

---

## 16 — Deployment (`16_deployment/`)

A aplicação base chegou a 2026-11-30 (PR #84; material da cadeira, não incluído): Streamlit, não se edita, e a
cópia que se altera vive em `16_deployment/`. A camada de features por música está em `ecac.serving`.
Falta correr a página Streamlit de pé: o que está verificado é o caminho que a página usa
(`contract.predict`), não a página em si.

**A aplicação dá a mesma previsão que o notebook? (16.1, 16.3)**
Sim, nas dez músicas da regra, e não só a classe: a **confiança também bate aos quatro decimais**.
`reports/tables/16.3_dez_musicas.csv`, gerado por `16_deployment/demo_16_3.py`.

**Como é que isso se prova, e não apenas se observa?**
Dez previsões que coincidem podiam coincidir por sorte. Por isso a demonstração compara, para cada música,
**as 80 colunas de entrada** com a linha que o notebook 14 usou: **800 de 800 iguais** (tolerância 1e−6).
Se os vectores de entrada são os mesmos e o estimador é o mesmo objecto, as previsões não *podem* divergir
— a tabela das dez passa a ser a demonstração em vez de ser o teste. E quando falha, falha a dizer *qual
coluna*, em vez de dizer "deu Q3 em vez de Q4".

**Porque é que o estimador é "o mesmo objecto"?**
Porque o notebook 14 grava o `gs.best_estimator_` em `artifacts/14_modelo_final.joblib` e o `train()` da app
copia-o. A 16.3 pede "with the same fitted parameters": assim é verdade por construção. Se a app reajustasse,
só seria verdade se as linhas, a ordem, a semente e as versões coincidissem todas — passaria a ser uma
coincidência que teríamos de esperar que acontecesse. Sem esse ficheiro (quem clona o repositório não tem
`artifacts/`), o `train()` reajusta nas 896 limpas com os hiperparâmetros da 14.2.

**As dez músicas foram escolhidas a dedo?**
Não, saem de uma regra escrita antes de ver resultados: ordenadas por `Audio_Song`, as **duas primeiras de
cada quadrante** (8) mais as **duas primeiras sem capa** (2). As duas sem capa estão lá de propósito, para a
previsão passar pela política de faltas da decisão 73 — são 20 das 409 músicas de teste que não têm capa.

**E como é que sabem que a app não está a "espiar" o id da música ou a pasta do quadrante?**
Porque os três ficheiros são **copiados para nomes neutros** num diretório temporário (`audio.mp3`,
`lyrics.txt`, `cover.jpg`) antes de entrarem, que é o que a página faz com os ficheiros carregados. As 800
colunas continuam a bater, logo nada depende do nome do ficheiro nem da pasta `Q1..Q4` — que é o rótulo, e a
regra 5 proíbe lê-lo como informação. Era o atalho mais fácil de cometer sem dar por isso.

**Houve alguma diferença?**
Uma, e não é de lógica: o `pulse_clarity` de uma música difere **1,2e−07** da matriz guardada (1,6e−06
desvios-padrão da coluna). Recalculado três vezes nesta máquina dá sempre o mesmo valor, por isso é float32
e a matriz da 10.1 ter sido calculada noutra máquina — o fenómeno da decisão 44. É por isso que a comparação
tem tolerância de 1e−6 e não exige igualdade exacta, com a razão escrita no código.

A 16.2, a 16.4 e a 16.5 respondem-se lendo o contrato, e é isso que está abaixo.

**O que é que a aplicação espera de um pipeline (16.2)?**
Sete exigências, todas verificáveis no código dela:
1. **Um estimador do scikit-learn com `predict` e `predict_proba`**, devolvido por `make_pipeline()` e
   gravado como `joblib.dump({"pipeline": …, "columns": […]})`.
2. **Entrada como `DataFrame` de uma linha**, com nomes de coluna e na ordem gravada no `joblib`
   (`_column_order`) — não um array anónimo.
3. **O mesmo esquema de colunas para todas as músicas.** O `_require_same_keys` recusa o treino se uma
   música devolver chaves diferentes; o `_require_stored_columns` recusa a previsão se o código e o
   `model.joblib` divergirem, e manda correr `python student_pipeline.py` outra vez.
4. **Uma música de cada vez.** O `feature_row` é chamado por música: nenhuma feature pode depender do
   conjunto.
5. **Valores escalares.** Um vetor tem de ser espalhado numa chave por dimensão.
6. **Tudo o que se ajusta vive dentro do pipeline**, para o estado ir no `joblib`. É a nossa regra 2, e a
   app chega-lhe por outro caminho: o vocabulário do TF-IDF tem de ser o do treino, logo o vectorizer tem
   de estar lá dentro.
7. **Falta é `float("nan")` nos números e `""` no texto.** A imputação é do pipeline, não das funções de
   features.

Duas assinaturas são fixas e o resto do corpo pode mudar: `predict(metadata, audio_path, lyrics_path,
cover_path)` e `train()` sem argumentos.

Evidência: `student_pipeline.py`, `contract.py` e o README da aplicação base (material da cadeira, não incluído).

**Uma coisa que já tínhamos feito a pensar nisto.**
O `ecac.imputation.numeric_part` é uma função com nome e não uma `lambda`, com o comentário «para o pipeline
poder ser guardado em ficheiro (16)». Uma `lambda` não se serializa, e sem isso o `joblib.dump` do modelo
final falhava. Foi a única parte do contrato que acertámos antes de o ver.

**E o que tem de mudar no nosso pipeline para caber (16.2, segunda metade)?**
Seis coisas. Nenhuma está implementada ainda — é o trabalho da 16.1:
1. **Features por música, não por matriz.** O `ecac.selection.engineered_data` lê matrizes já calculadas de
   `artifacts/features/`; a app dá um ficheiro de cada vez. As funções de domínio já trabalham música a
   música (`ecac.audio.audio_features(y, sr)`, `ecac.covers.cover_row(path)`,
   `ecac.lyrics.lyric_features(text, title)`), mas é preciso uma camada que as chame por caminho e devolva
   as colunas com **os mesmos nomes** da matriz de treino.
2. **O áudio carrega-se por caminho, a 22 050 Hz mono.** O `ecac.audio.load_audio` recebe um id de música,
   não um caminho (decisão 48, e ler à taxa nativa enviesa o centroide).
3. **As letras precisam do `Title`.** A `title_mentions` conta o título dentro da letra; o
   `lyric_features(lyrics_path)` da app só recebe o caminho. Sem passar o título, a feature fica a 0 em
   todas as músicas e as dez da 16.3 deixam de bater. O corpo do `feature_row` pode mudar, por isso
   passa-se lá.
4. **Os metadados chegam crus e em texto, e uma célula vazia é uma chave ausente**, não `""`. O
   `clean_metadata` e o `_song_metadata` apagam as chaves em branco. O nosso `MetadataImputer` espera as 8
   colunas presentes, por isso há que repor as chaves antes de lhe entregar a linha.
5. **Escolher as colunas por lista do que entra, não do que sai.** O menu da app manda a linha inteira do
   `metadata.csv`, incluindo `MoodsAll`, `Moods`, `Themes` e `Relevance` — as colunas de fuga que a 3.3
   confirmou e a decisão 9 tirou. Uma lista negativa deixa entrar o que for acrescentado no futuro.
6. **O ambiente da app tem de ter o `ecac` instalado.** O `joblib` guarda as nossas classes
   (`TagEncoder`, `MetadataImputer`) pelo caminho de import; e o treino faz-se com
   `python student_pipeline.py` e não chamando `train()` à mão, senão ficam gravadas como `__main__.X` e a
   página não as abre. O léxico de Warriner não vai na pasta da app: descarrega-se com
   `ecac.lyrics.download_warriner()` (decisão 40, sem licença para redistribuir).

**Dos campos de metadados que o modelo usa, quais existiriam para uma música que ainda não está em catálogo
nenhum (16.4)?**
O modelo usa 8 colunas de metadados (decisão 9): `Duration`, `Year`, `LowestYear`, `ActualYear`, `Genres`,
`GenreWeights`, `Styles`, `StyleWeights`. Separam-se em três grupos:
- **`Duration` existe sempre**, e não é sequer um campo: mede-se do próprio ficheiro de áudio.
- **`Year` existe** para quem submete a música — é o ano em que ela foi feita. Já o `LowestYear` (primeira
  edição) e o `ActualYear` (ano original da gravação) são artefactos de catálogo: para uma música nova não
  há edições anteriores nem gravação original diferente, e os dois colapsam no `Year`. A nossa regra de
  irmãs (`fill_dates`) faz exactamente isso sozinha, o que é uma boa notícia.
- **As quatro colunas de tags não existem.** `Genres` e `Styles` são tags editoriais do AllMusic, e os pesos
  também. Uma música fora de qualquer catálogo não as tem, por definição.

**E o que é que isso implica para o modelo (16.4)?**
As tags chegam vazias, o `split_tags` dá listas vazias, e o `MetadataImputer` tenta a sua regra — `Genres` ←
género mais frequente dos seus `Styles` — que também falha, porque os `Styles` estão vazios. O `TagEncoder`
devolve zeros em todas as tags, **sem indicador de falta** (decisão 39). Ou seja: uma música nova é
classificada pelo áudio, pelas letras e pela capa, com o bloco dos metadados a contribuir medianas e um
vetor de tags todo a zeros.

**Quanto é que isso custa?**
**0,026 de macro F1, em 4 de 5 folds** — uma *direção*, não uma separação pela regra da #47
(`16.4_sem_tags.csv`, medido por `16_deployment/medir_tags.py`). É pouco, e nem isso se separa do ruído: uma
música fora de catálogo é classificada praticamente só pelo áudio, pelas letras e pela capa, e perde pouco.

**E não é o 0,026 da 15.1, por coincidência.** A 15.1 mediu o `Styles` *baralhado*; aqui estão as quatro
colunas de tags *a vazio*. Baralhar as mesmas quatro custa **0,060 (5 de 5 folds, separa-se)** — mais do
dobro. Disse ao Gonçalo que o sinal não se adivinhava e fiz bem em não adivinhar: teria apostado no
contrário.

**Porque é que tirar custa menos do que baralhar?** Com as tags a zero, todas as músicas ficam com o mesmo
vetor: o bloco deixa de informar, mas não **engana** — a direção da LDA ligada às tags passa a contribuir
uma constante, e os vizinhos continuam a vir do áudio, das letras e das capas. Com as tags baralhadas, cada
música recebe tags *activamente erradas* e é empurrada para o sítio errado. Informação errada é pior do que
informação nenhuma.

**Como é que isto se mede sem medir outra coisa?** O modelo é ajustado como em produção (com tags no treino,
porque as músicas de treino têm-nas) e a condição muda **só na validação** — é a situação real: o modelo já
existe e a música nova é que chega sem tags. Ajustar sem tags dos dois lados mediria uma ablação de
features, que é outra pergunta. As duas condições correm sobre as mesmas colunas e os mesmos folds, com o
`evaluate(..., keep_models=True)` que a 15.1 usa.

**E porque é que aqui a regra dos 4 de 5 vale, se na 15.1 não valia?** Porque são **duas condições fixadas
de antemão**, não um filtro sobre muitas entradas: não há comparações múltiplas para corrigir. É a distinção
que a #70 fixou.

Evidência: `src/ecac/imputation.py` (`NUMERIC`, `TAGS`, `fill_dates`, `MetadataImputer`), decisões 9 e 39,
`reports/tables/15.1_entradas.csv`.

**O que faz a aplicação quando falta um campo, e porquê (16.5)?**
Há dois níveis, e convém não os confundir.

*O que a app faz por si:* o `clean_metadata` apaga a chave (uma célula vazia não chega como `""`, chega
ausente); o `receipt` mostra na página quais as entradas que foram enviadas e quais faltaram; e o `predict`
monta a linha com `row.get(name, np.nan)`, logo uma coluna gravada que o código não produza entra como
`NaN`. Um ficheiro que não se carrega chega como `None`.

*O que nós decidimos fazer (decisão 73):* **não herdar os indicadores de falta do protótipo.** O
`metadata_features` que vem na app cria `duration_missing` e `year_missing` e imputa pela mediana. A
mediana mantém-se — é a nossa política —, mas os indicadores saem, pela razão da decisão 39: a falta neste
dataset depende do quadrante (p = 5e-6 na falta injetada; o `truth_readme` diz MAR sobre o alvo). Um
indicador de falta mediria **como o dataset foi danificado**, não a música, e numa música nova mediria
ainda menos: ela não foi danificada por ninguém, mas chegaria com os mesmos indicadores a 1 das músicas de
treino às quais o rótulo foi escondido. É fuga disfarçada de boa prática.

A política que fica é a do pipeline, igual à do treino: mediana do treino nos números, regra de irmãs nas
datas, `Genres` ← género mais frequente dos seus `Styles`, e lista vazia (→ zeros) nos `Styles` e nos pesos,
que não têm coluna irmã que os revele. Ficheiros em falta: as funções de features devolvem as mesmas chaves
com `NaN` e o imputer do pipeline enche-as — nunca se devolve um número de colunas diferente, senão o
`_require_stored_columns` recusa a previsão.

Evidência: `student_pipeline.py` da aplicação base (material da cadeira, não incluído; `metadata_features`, `predict`), `contract.py`
(`clean_metadata`, `receipt`), `src/ecac/imputation.py`, decisões 39 e 73.

**Porque é que o `train()` da app não serve como está (liga à 16.3)?**
Porque ele ajusta nas linhas **cruas** do `metadata.csv` menos o `test_songs.csv`: ficam as 18 cópias exatas
(decisão 10), as 17 músicas que partilham gravação ou canção com o teste (decisão 14) e os erros que a 4.3
repara. Não são as nossas 896. A 16.3 pede previsões **idênticas** às do notebook, e isso só acontece se o
modelo for o mesmo — logo o `train()` tem de passar pelas nossas regras (`load_cleaned_dataset` →
`split_test` → as mesmas features). O corpo do `train` pode mudar; os argumentos é que não. Apontaram-no o
Emerson e o Gonçalo, nos dois lados, na issue #20.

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

- [ ] Hipótese do mecanismo da `Relevance` (3.3): agora com ρ = 0,54 com a valência.
- [x] ~~**4.2.3** (notebook 04) mostra o leakage da imputação por quadrante com um kNN só com a `Duration`. Depois da indicação do professor sobre a 3.3, decidir com o dono da 4.2 se fica assim (é uma demonstração, não EDA) ou se passa a estatística (ε² da `Duration` antes e depois da imputação).~~ → ficam as duas: a demonstração com o kNN e o ε² ao lado (#34, Gonçalo, 2026-11-06).
- [x] ~~Descartar `Themes`/`ThemeWeights` ou manter e verificar em 15.3~~ → descartar (2026-10-10).
- [x] ~~O que fazer às 281 músicas Q3 sem áudio (4.2 / 4.5)~~ → não existem: cópia local incompleta (#22, 2026-10-24).
- [x] ~~Letras trocadas? *Getting Closer* (McCartney) e *Getting Better* (Beatles) têm Jaccard 0,72 → 4.3.~~ → não se faz nada: a música de dev já saiu (#14) e corrigir obrigaria a decidir pelo conteúdo do teste; fica como limitação (#36, 2026-11-06).
- [x] ~~**4.1:** validar com Gonçalo e Martim o grupo da CV (opção B, decisão #16) e a retirada do dev das versões de músicas de teste (#14).~~ — **validada pelos três** (Martim, 2026-11-28, comentário no #75). A #16 cumpre o enunciado por construção (B é superconjunto de A) e custa 12 grupos; na #14, o argumento que fecha é a **direção do erro** — usar a identidade das músicas de teste para retirar 17 linhas de *dev* **baixa** o score que se reporta, ao contrário de uma violação da regra 1. Consequência para a 14.4: a #14 fecha as gravações e canções que atravessam a fronteira, **mas não os artistas**, que ficam para medir.
- [x] ~~**4.4:** validar com Emerson e Gonçalo que 4.4 não retira nenhuma linha (#29) — afeta o dataset de 4.6 — e o espaço multivariado sem `LowestYear` (#28).~~ — **validadas pelos três** (Gonçalo: #29 em 2026-11-06, #28 em 2026-11-23; Emerson: as duas em 2026-11-28, na revisão do #75). A #29 é a que tem consequência fora da 4.4: é por ela que a 4.6 não retira linhas além das da 4.1, e é por ela que a linha "4.4/4.5" da Exp. 2 dá exatamente 0,0000 — o zero é a confirmação da decisão à quarta casa, não um empate. A #28 custa 462 músicas invisíveis a qualquer método multivariado, e o argumento que a fecha é que exigir o `LowestYear` deixaria **nenhum** dos 4 registos com `ActualYear` < 1950.
- [x] **4.5:** validar a decisão #31 (acrescentar "mesma capa" ao grupo da CV) com o Emerson, que tem a secção 8, e abrir um PR `infra/` para a inversão com vírgula no `artist_key` (`The Heptones` / `Heptones, The`). — **Gonçalo: de acordo com a #31 (2026-11-06)**; aplicadas pelo Gonçalo, com o acordo do Emerson (decisão #37, 2026-11-06).
- [x] **7–14 (reprodutibilidade):** validar com Gonçalo e Martim a decisão #44 — cada comparação corre numa só máquina e os números do relatório são gerados no fim, numa só máquina. Na 4.2.3 o mesmo código dá accuracy 0,344 (macOS) e 0,375 (Windows). — **validada pelos três (Gonçalo, 2026-11-23)**; a ressalva do Martim (fixar as versões das bibliotecas) ficou feita no `requirements-lock.txt` (#64).
- [x] ~~**7.1 / 9:** validar com o Gonçalo a ressalva à #35 (#46): a Exp. 1 e o passo "raw" da Exp. 2 usam os dados crus da #45; o limpo é a entrada a partir do passo "cleaned". E com o Martim, dono da 9, as colunas do passo "raw" (#45).~~ — **validada pelos três** (Martim, 2026-11-28, comentário no #75). O ponto decisivo na #45 é o confundimento: com a alternativa (a) o passo "raw" teria 1 coluna e o "cleaned" 4, e a Exp. 2 mediria "mais colunas" ao mesmo tempo que "dados limpos". Fica registado que "as read" é interpretado como "sem limpeza" e não como "sem conversão de tipo" — e a 14.6, que compara contra este baseline, herda a interpretação e tem de a declarar.
- [x] **8.4:** validar com Gonçalo e Martim o protocolo daqui em diante = artist-disjoint (#47). — **validada pelos três (Gonçalo, 2026-11-23)**.
- [x] ~~**12:** o Gonçalo validou a célula final (#67) no #73 e fica com a troca da representação provisória da 13 por essa célula; falta a validação do Martim (#64–#67).~~ — **validadas pelos três** (Martim, 2026-11-28, comentário no #73), com uma **reserva registada na #67**: o empate que decidiu a célula é na macro F1 agregada (+0,006, 2 de 5 folds), mas por classe as duas células não empatam e em sentidos opostos — recall do Q4 **0,231** contra 0,366 (ambas melhor em 4 de 5) e do Q3 0,868 contra 0,792 (engenheiradas melhor em 4 de 5). Não é motivo para trocar a célula (seria mudar o nível a que se olha depois de ver os números, contra a ressalva da #47), **é matéria da 14.5 e da 14.7**.
