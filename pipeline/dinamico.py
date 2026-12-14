"""Modelo bayesiano dinámico: el ataque y la defensa de cada equipo cambian con el tiempo.

Estado: [mu, local, ataque_1, defensa_1, ..., ataque_n, defensa_n] ~ Normal(m, P), con covarianza completa.
  Goles del local  ~ Poisson(exp(mu + local + ataque_l + defensa_v))
  Goles de visita  ~ Poisson(exp(mu + ataque_v + defensa_l))
Entre fechas, cada fuerza da un paseo aleatorio: su varianza crece q por día (pretemporadas incluidas).
Tras cada partido, la normal se actualiza con la aproximación de Laplace (filtro de Kalman extendido iterado),
como en los modelos de estado de Koopman y Lit (2015) y Glickman y Stern (1998).
Cada pronóstico usa solo partidos anteriores y promedia sobre la incertidumbre de las fuerzas (muestras de la normal),
así que también da un margen: la desviación de la probabilidad entre muestras.

python pipeline/dinamico.py  -> elige q en 2014-2016 y compara con Dixon-Coles desde julio de 2016
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

RAIZ = Path(__file__).resolve().parents[1]
G = np.arange(11)
LGF = gammaln(G + 1)
RHO = -0.06           # corrección de Dixon-Coles para marcadores bajos, fija (el ajuste actual da -0.061)
NUEVO = (-0.15, 0.15)  # un equipo recién ascendido empieza abajo del promedio


def probabilidades(eta_l, eta_v):
    """eta: log de goles esperados (vector de muestras) -> (n, 3) local, empate, visita, con la corrección rho."""
    lam, mu = np.exp(eta_l)[:, None], np.exp(eta_v)[:, None]
    pl = np.exp(G * np.log(lam) - lam - LGF)
    pv = np.exp(G * np.log(mu) - mu - LGF)
    p = pl[:, :, None] * pv[:, None, :]
    l, v = lam[:, 0], mu[:, 0]
    p[:, 0, 0] *= 1 - l * v * RHO
    p[:, 0, 1] *= 1 + l * RHO
    p[:, 1, 0] *= 1 + v * RHO
    p[:, 1, 1] *= 1 - RHO
    p /= p.sum((1, 2), keepdims=True)
    return np.stack([np.tril(p, -1).sum((1, 2)), np.trace(p, axis1=1, axis2=2), np.triu(p, 1).sum((1, 2))], 1)


def filtrar(partidos: pd.DataFrame, q: float = 5e-5, s0: float = .3, muestras: int = 200, semilla: int = 0) -> pd.DataFrame:
    """Recorre los partidos en orden; antes de cada uno guarda el pronóstico, después actualiza."""
    partidos = partidos.sort_values("fecha", kind="stable")
    equipos = sorted(set(partidos.local) | set(partidos.visita))
    pos = {e: 2 + 2 * k for k, e in enumerate(equipos)}
    n = 2 + 2 * len(equipos)
    m = np.zeros(n)
    m[0], m[1] = np.log(1.2), .25
    P = np.diag([.05, .02] + [s0 ** 2] * (n - 2))
    visto, anterior = set(), None
    rng = np.random.default_rng(semilla)
    filas = []
    for r in partidos.itertuples():
        f = pd.Timestamp(r.fecha)
        if anterior is not None and f > anterior:  # paseo aleatorio entre fechas
            P[np.arange(2, n), np.arange(2, n)] += q * (f - anterior).days
        anterior = f
        for e in (r.local, r.visita):
            if e not in visto:  # equipo nuevo: prior de ascendido, sin correlación con los demás
                k = pos[e]
                P[[k, k + 1], :] = 0; P[:, [k, k + 1]] = 0
                P[k, k] = P[k + 1, k + 1] = s0 ** 2
                m[k], m[k + 1] = NUEVO
                visto.add(e)
        al, dl, av, dv = pos[r.local], pos[r.local] + 1, pos[r.visita], pos[r.visita] + 1
        H = np.zeros((2, n))
        H[0, [0, 1, al, dv]] = 1
        H[1, [0, av, dl]] = 1
        # pronóstico: promedio sobre muestras de la normal de (eta_local, eta_visita)
        S = H @ P @ H.T
        eta = rng.multivariate_normal(H @ m, S, muestras)
        pr = probabilidades(eta[:, 0], eta[:, 1])
        filas.append((r.fecha, r.local, r.visita, *pr.mean(0), *pr.std(0)))
        # actualización: Kalman extendido iterado con observaciones Poisson (enlace log)
        y = np.array([r.goles_local, r.goles_visita], float)
        th = m.copy()
        for _ in range(4):
            lam = np.exp(H @ th)
            z = H @ th + (y - lam) / lam
            K = P @ H.T @ np.linalg.inv(H @ P @ H.T + np.diag(1 / lam))
            th = m + K @ (z - H @ m)
        m, P = th, P - K @ H @ P
        P = (P + P.T) / 2
    salida = pd.DataFrame(filas, columns=["fecha", "local", "visita", "d_local", "d_empate", "d_visita", "sd_local", "sd_empate", "sd_visita"])
    salida.attrs["estado"] = {"mu": m[0], "local": m[1], **{e: (m[k], m[k + 1]) for e, k in pos.items()}}  # medias tras el último partido
    return salida


def _rps(p, res):
    y = np.eye(3)[res.map({"L": 0, "E": 1, "V": 2}).to_numpy()]
    return (((np.cumsum(p, 1) - np.cumsum(y, 1))[:, :2]) ** 2).sum(1) / 2


def main():
    from backtest import COLS, metricas
    p = pd.read_csv(RAIZ / "data/gold/partidos.csv")
    ajuste = (p.fecha >= "2014-07-01") & (p.fecha < "2016-07-01")
    print("Elección de q con 2014-07 a 2016-06 (RPS):")
    mejor = None
    for q in (2e-5, 5e-5, 1e-4, 2e-4, 4e-4):
        d = filtrar(p[p.fecha < "2016-07-01"], q=q, muestras=50)
        rps = _rps(d[ajuste[p.fecha < "2016-07-01"].to_numpy()][["d_local", "d_empate", "d_visita"]].to_numpy(),
                   p[ajuste].resultado).mean()
        print(f"  q = {q:.0e}  RPS {rps:.4f}")
        mejor = min(mejor or (9, q), (rps, q))
    q = mejor[1]
    d = filtrar(p, q=q)
    bt = pd.read_csv(RAIZ / "data/gold/backtest.csv")
    t = bt.merge(d, on=["fecha", "local", "visita"], validate="one_to_one").dropna(subset=["casa_local"])
    dc, din = t[COLS].to_numpy(), t[["d_local", "d_empate", "d_visita"]].to_numpy()
    tabla = pd.DataFrame({"dixon_coles": metricas(dc, t.resultado), "dinamico": metricas(din, t.resultado),
                          "casas": metricas(t[["casa_local", "casa_empate", "casa_visita"]].to_numpy(), t.resultado)}).T
    dlt = _rps(din, t.resultado) - _rps(dc, t.resultado)
    rng = np.random.default_rng(0)
    bs = [dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(4000)]
    print(f"\nq = {q:.0e}; {len(t)} partidos desde julio de 2016 (los mismos del backtest de Dixon-Coles)")
    print(tabla.round(4).to_string())
    print(f"Diferencia de RPS dinámico - Dixon-Coles: {dlt.mean():+.4f}  IC 95 % [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
    print(f"Margen típico (desv. de la prob. de local entre muestras): {t.sd_local.median():.3f}")
    return q, tabla, d


if __name__ == "__main__":
    main()
