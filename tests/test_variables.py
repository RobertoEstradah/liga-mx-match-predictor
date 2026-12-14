import pandas as pd

import variables


def test_sin_fuga_del_resultado():
    """Las variables de un partido no dependen de su propio marcador, y sí cambian las del siguiente."""
    p = pd.read_csv("data/gold/partidos.csv").head(400)
    a = variables.calcular(p)
    k = 300
    p.loc[k, "goles_local"] += 5
    b = variables.calcular(p)
    assert a.iloc[:k + 1].equals(b.iloc[:k + 1])
    assert not a.iloc[k + 1:].equals(b.iloc[k + 1:])
