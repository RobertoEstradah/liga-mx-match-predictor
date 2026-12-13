import numpy as np
import pandas as pd

from modelo import Modelo, ajustar


def test_probabilidades_suman_uno():
    m = Modelo(["A", "B"], np.array([0.2, -0.2]), np.array([-0.1, 0.1]), 0.3, -0.1)
    assert abs(m.marcadores("A", "B").sum() - 1) < 1e-9
    assert abs(sum(m.resultado("A", "B")) - 1) < 1e-9


def test_recupera_parametros_simulados():
    rng = np.random.default_rng(0)
    eq = list("ABCDEF")
    ata = np.array([0.4, 0.2, 0.0, 0.0, -0.2, -0.4])
    de = np.array([-0.3, -0.1, 0.0, 0.1, 0.1, 0.2])
    filas, dia = [], pd.Timestamp("2020-01-01")
    for _ in range(40):
        for i in range(6):
            for j in range(6):
                if i != j:
                    filas.append((dia, eq[i], eq[j],
                                  rng.poisson(np.exp(ata[i] + de[j] + 0.3)),
                                  rng.poisson(np.exp(ata[j] + de[i]))))
        dia += pd.Timedelta(days=7)
    d = pd.DataFrame(filas, columns=["fecha", "local", "visita", "goles_local", "goles_visita"])
    m = ajustar(d, dia, xi=0.0, anios=10)
    assert abs(m.ventaja_local - 0.3) < 0.06
    assert np.corrcoef(m.ataque, ata)[0, 1] > 0.95
    p_local, _, p_visita = m.resultado("A", "F")
    assert p_local > 0.6 > p_visita
