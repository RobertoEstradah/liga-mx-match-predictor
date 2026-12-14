import numpy as np
import pandas as pd

import dinamico


def test_pronostico_sin_fuga_y_suma_uno():
    p = pd.read_csv("data/gold/partidos.csv").head(300)
    a = dinamico.filtrar(p, muestras=50)
    k = 250
    p.loc[k, "goles_visita"] += 4
    b = dinamico.filtrar(p, muestras=50)
    cols = ["d_local", "d_empate", "d_visita"]
    assert np.allclose(a[cols].sum(1), 1)
    assert a.iloc[:k + 1].equals(b.iloc[:k + 1])                 # el pronóstico de k no ve su resultado
    assert not np.allclose(a[cols].iloc[k + 1:], b[cols].iloc[k + 1:])
