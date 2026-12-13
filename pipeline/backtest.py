"""Backtest walk-forward: reajusta cada 14 días con datos pasados y predice los partidos siguientes.

Compara tres pronósticos con las mismas métricas:
  modelo   Dixon-Coles
  casas    momios promedio de cierre, sin margen (lo que el mercado sabía justo antes del partido)
  base     frecuencia histórica de local / empate / visita en la ventana de ajuste
"""
import numpy as np
import pandas as pd

from modelo import ajustar

COLS = ["p_local", "p_empate", "p_visita"]


def predecir(partidos: pd.DataFrame, desde: str, hasta: str | None = None, xi: float = 0.003, cada: int = 14) -> pd.DataFrame:
    fechas = pd.date_range(desde, hasta or partidos.fecha.max() + pd.Timedelta(days=1), freq=f"{cada}D")
    filas = []
    for ini, fin in zip(fechas[:-1], fechas[1:]):
        prueba = partidos[(partidos.fecha >= ini) & (partidos.fecha < fin)]
        if prueba.empty:
            continue
        m = ajustar(partidos, ini, xi=xi)
        pasado = partidos[(partidos.fecha < ini) & (partidos.fecha >= ini - pd.Timedelta(days=365 * 4))]
        base = pasado.resultado.value_counts(normalize=True).reindex(["L", "E", "V"]).to_numpy()
        for r in prueba.itertuples():
            if r.local in m.equipos and r.visita in m.equipos:  # equipo recién llegado: sin historia
                filas.append((r.fecha, r.local, r.visita, r.resultado, *m.resultado(r.local, r.visita),
                              r.p_casa_local, r.p_casa_empate, r.p_casa_visita, *base))
    return pd.DataFrame(filas, columns=["fecha", "local", "visita", "resultado", *COLS,
                                        "casa_local", "casa_empate", "casa_visita",
                                        "base_local", "base_empate", "base_visita"])


def metricas(p: np.ndarray, resultado: pd.Series) -> dict:
    """p: n x 3 (local, empate, visita). RPS es la métrica estándar para resultados ordenados."""
    y = np.eye(3)[resultado.map({"L": 0, "E": 1, "V": 2}).to_numpy()]
    rps = (((np.cumsum(p, 1) - np.cumsum(y, 1))[:, :2]) ** 2).sum(1) / 2
    return {
        "log_loss": float(-np.log((p * y).sum(1)).mean()),
        "rps": float(rps.mean()),
        "brier": float(((p - y) ** 2).sum(1).mean()),
        "acierto": float((p.argmax(1) == y.argmax(1)).mean()),
    }


def comparar(pred: pd.DataFrame) -> pd.DataFrame:
    pred = pred.dropna(subset=["casa_local"])
    return pd.DataFrame({
        "modelo": metricas(pred[COLS].to_numpy(), pred.resultado),
        "casas": metricas(pred[["casa_local", "casa_empate", "casa_visita"]].to_numpy(), pred.resultado),
        "base": metricas(pred[["base_local", "base_empate", "base_visita"]].to_numpy(), pred.resultado),
    }).T.assign(partidos=len(pred))
