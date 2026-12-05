"""Testes da 16.3 pela **interface** da aplicação: as dez músicas, pela página, contra o notebook.

A 16.3 pede que cada transformação do pipeline corra outra vez na aplicação, na mesma ordem e com os
mesmos parâmetros ajustados, e que se demonstre com dez músicas do teste. O `16_deployment/demo_16_3.py`
já o verifica pelo `contract.predict`, que é a porta que a página usa; isto verifica o resto do
caminho — escolher a música no menu, as caixas a pré-encher, os três ficheiros carregados pelos
*uploaders*, o botão, e o número que aparece no ecrã.

Vale a pena existir porque a parte frágil não é o modelo: é a ligação. O `app.py` e o `contract.py`
podem ser mexidos (o README da app convida a isso), e uma mudança no formulário quebra a identidade
sem quebrar nada que dê erro. Foi o que me aconteceu a escrever isto, e o segundo teste existe por
causa disso — ver o comentário do `test_os_uploads_chegam_ao_predict`.

A página mostra as probabilidades **arredondadas ao ponto percentual**, por isso a comparação aqui é a
essa resolução. A igualdade aos quatro decimais é a do `demo_16_3.py` e do `16.3_dez_musicas.csv`.

Precisa dos dados locais, do `streamlit` instalado e do `16_deployment/model.joblib` (escrito por
`python student_pipeline.py` de dentro de `16_deployment/`). Demora ~1 min. Correr, na raiz do
repositório (igual em Windows e macOS):

    python tests/test_16_3_pagina.py           # ou: python -m pytest tests/ -k pagina

Se faltar alguma dessas três coisas, o teste **diz qual e sai sem falhar** — não se marca como
passado o que não correu.
"""
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
APP = RAIZ / "16_deployment"
MIME = ("audio/mpeg", "text/plain", "image/jpeg")


def _requisitos() -> str | None:
    """A razão para não correr, ou None se estiver tudo."""
    try:
        import streamlit  # noqa: F401
    except ImportError:
        return "o streamlit não está instalado (pip install -r 16_deployment/requirements.txt)"
    if not (APP / "model.joblib").is_file():
        return "falta o 16_deployment/model.joblib (correr `python student_pipeline.py` lá dentro)"
    from ecac.config import TABLES
    if not (TABLES / "16.3_dez_musicas.csv").is_file():
        return "falta o reports/tables/16.3_dez_musicas.csv (correr `python demo_16_3.py`)"
    return None


# Corrido como script, o `__main__` em baixo verifica os requisitos e sai sem falhar. **Recolhido pelo
# `pytest tests/`, isso não acontecia**: sem o streamlit ou sem o model.joblib os testes falhavam, em vez
# de saltarem — que é precisamente a armadilha que este ficheiro diz querer evitar. Apanhou-o o Emerson na
# revisão do #90. O `pytest` é opcional no projeto, por isso o import é protegido.
_RAZAO = _requisitos()
try:
    import pytest

    pytestmark = pytest.mark.skipif(
        _RAZAO is not None, reason=f"16.3 pela interface não corrida: {_RAZAO}"
    )
except ImportError:  # sem pytest, o ficheiro corre como script
    pass


def _pagina():
    """Uma instância nova da página, já corrida uma vez. `sys.path` leva o diretório da app."""
    from streamlit.testing.v1 import AppTest
    if str(APP) not in sys.path:
        sys.path.insert(0, str(APP))
    at = AppTest.from_file(str(APP / "app.py"), default_timeout=600)
    at.run()
    return at


def _escolher_e_prever(at, sid: str, artista: str, titulo: str, media: dict) -> tuple[str, str, list]:
    """Faz o que uma pessoa faz: escolhe no menu, carrega os ficheiros, carrega em Predict."""
    rotulo = next(o for o in at.selectbox[0].options
                  if o.startswith(f"{str(artista).strip()} — {str(titulo).strip()}"))
    at.selectbox[0].select(rotulo).run()
    for i, chave in enumerate(("audio_path", "lyrics_path", "cover_path")):
        caminho = media[chave]
        if caminho is not None:
            at.file_uploader[i].upload(caminho.name, caminho.read_bytes(), MIME[i])
    # NÃO chamar at.run() aqui. Os uploaders estão dentro de um `st.form`, e um run entre o upload e o
    # submit descarta os valores pendentes: a página prevê só com os metadados e dá outro número, sem
    # erro nenhum. É o que o segundo teste apanha.
    at.button[0].click().run()
    assert not at.exception, f"{sid}: a página levantou {at.exception[0].value!r}"
    quadrante = at.metric[0].value
    percentagem = next((m.value for m in at.metric[1:] if m.label == quadrante), None)
    ausentes = list(at.dataframe[-1].value.iloc[:, 0]) if at.dataframe else []
    return quadrante, percentagem, ausentes


def _dez_musicas():
    from ecac.config import TABLES
    from ecac.data import load_cleaned_dataset
    songs = load_cleaned_dataset().set_index("Audio_Song")
    tabela = pd.read_csv(TABLES / "16.3_dez_musicas.csv", encoding="utf-8")
    return songs, tabela


def test_a_pagina_reproduz_o_notebook() -> None:
    """As dez músicas pela página dão o quadrante e a percentagem do notebook."""
    sys.path.insert(0, str(APP))
    import student_pipeline as sp

    songs, tabela = _dez_musicas()
    divergentes = []
    for _, linha in tabela.iterrows():
        sid = linha["música"]
        s = songs.loc[sid]
        media = sp.song_media(sid, s.Lyric_Song)
        q, pct, _ = _escolher_e_prever(_pagina(), sid, s.Artist, s.Title, media)
        esperado = (linha["previsão (notebook)"], f"{float(linha['confiança (notebook)']):.0%}")
        if (q, pct) != esperado:
            divergentes.append(f"{sid}: página {q} {pct} · notebook {esperado[0]} {esperado[1]}")
    assert not divergentes, "a página não reproduz o notebook:\n  " + "\n  ".join(divergentes)
    print(f"  as {len(tabela)} músicas pela página: quadrante e percentagem iguais ao notebook")


def test_os_uploads_chegam_ao_predict() -> None:
    """Os ficheiros carregados têm de chegar ao `predict`, e a página tem de o mostrar.

    Existe por uma razão concreta: com um `at.run()` entre o upload e o submit, o formulário perde os
    uploads e a página prevê só com os metadados — **sem dar erro**, só com outro número. Se alguém
    reestruturar o formulário no `app.py` e isto voltar a acontecer, é este teste que apanha, pelo
    painel "Absent" da própria página.
    """
    sys.path.insert(0, str(APP))
    import student_pipeline as sp

    songs, tabela = _dez_musicas()
    sid = next(l["música"] for _, l in tabela.iterrows()
               if sp.song_media(l["música"], songs.loc[l["música"], "Lyric_Song"])["cover_path"])
    s = songs.loc[sid]
    media = sp.song_media(sid, s.Lyric_Song)
    _, _, ausentes = _escolher_e_prever(_pagina(), sid, s.Artist, s.Title, media)
    ficheiros = {"audio file", "lyrics file", "cover image"}
    assert not (ficheiros & set(ausentes)), (
        f"{sid}: a página diz que estes ficheiros faltaram, mas foram carregados: "
        f"{sorted(ficheiros & set(ausentes))}. O formulário está a perder os uploads."
    )
    print(f"  {sid}: os três ficheiros chegaram ao predict (o painel 'Absent' não os lista)")


if __name__ == "__main__":
    razao = _requisitos()
    if razao:
        print(f"NÃO CORRIDO: {razao}")
        raise SystemExit(0)
    test_os_uploads_chegam_ao_predict()
    test_a_pagina_reproduz_o_notebook()
    print("ok")
