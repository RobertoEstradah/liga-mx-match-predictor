"""Experimento: ¿mejora LightGBM a Dixon-Coles con variables de contexto?

Usa las probabilidades fuera de muestra de Dixon-Coles (data/gold/backtest.csv) como variables, más las de variables.py.
Walk-forward por semestres: cada bloque se predice con un modelo entrenado solo con los partidos anteriores.
Los momios de las casas nunca entran como variable: son la vara contra la que se mide.

python pipeline/ml.py  -> tabla en consola y data/gold/ml.csv
"""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backtest import COLS, metricas
import variables

RAIZ = Path(__file__).resolve().parents[1]
CONTEXTO = ["pi_local", "pi_visita", "pi_dif", "elo_dif", "altitud", "altitud_dif", "viaje_km", "descanso_local", "descanso_visita"]
Y = {"L": 0, "E": 1, "V": 2}


PI = ["pi_local", "pi_visita", "pi_dif"]


def _lgbm():
    return lgb.LGBMClassifier(n_estimators=250, learning_rate=.02, num_leaves=7, min_child_samples=60,
                              subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_lambda=5, verbose=-1)


def _logistica():
    return make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=2000))


def modelos():
    return {
        "lgbm_dc_contexto": (_lgbm, COLS + CONTEXTO),
        "lgbm_contexto": (_lgbm, CONTEXTO),
        "logistica_dc": (_logistica, COLS),            # solo recalibra Dixon-Coles
        "logistica_dc_pi": (_logistica, COLS + PI),
        "logistica_dc_contexto": (_logistica, COLS + CONTEXTO),
    }


def _rps(p, y):
    return (((np.cumsum(p, 1) - np.cumsum(np.eye(3)[y], 1))[:, :2]) ** 2).sum(1) / 2


def main():
    p = pd.read_csv(RAIZ / "data/gold/partidos.csv")
    bt = pd.read_csv(RAIZ / "data/gold/backtest.csv")
    d = bt.merge(variables.calcular(p), on=["fecha", "local", "visita"], how="left", validate="one_to_one")
    d["fecha"] = pd.to_datetime(d.fecha)
    d = d.dropna(subset=["casa_local"]).reset_index(drop=True)
    y = d.resultado.map(Y).to_numpy()
    cortes = pd.date_range("2018-07-01", d.fecha.max() + pd.Timedelta(days=1), freq="6MS")
    cortes = cortes.append(pd.DatetimeIndex([d.fecha.max() + pd.Timedelta(days=1)]))
    pred = {k: np.full((len(d), 3), np.nan) for k in modelos()}
    for ini, fin in zip(cortes[:-1], cortes[1:]):
        tr, te = (d.fecha < ini).to_numpy(), ((d.fecha >= ini) & (d.fecha < fin)).to_numpy()
        if not te.any():
            continue
        for k, (crear, cols) in modelos().items():
            m = crear().fit(d.loc[tr, cols], y[tr])
            pred[k][te] = m.predict_proba(d.loc[te, cols])
    ok = ~np.isnan(next(iter(pred.values()))[:, 0])
    t = d[ok]
    tabla = {"dixon_coles": metricas(t[COLS].to_numpy(), t.resultado),
             **{k: metricas(v[ok], t.resultado) for k, v in pred.items()},
             "casas": metricas(t[["casa_local", "casa_empate", "casa_visita"]].to_numpy(), t.resultado)}
    tabla = pd.DataFrame(tabla).T.assign(partidos=int(ok.sum()))
    # diferencia de RPS contra Dixon-Coles partido a partido, con intervalo bootstrap del 95 %
    base, rng = _rps(t[COLS].to_numpy(), y[ok]), np.random.default_rng(0)
    for k, v in pred.items():
        dlt = _rps(v[ok], y[ok]) - base
        bs = [dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(4000)]
        tabla.loc[k, ["d_rps", "ic_bajo", "ic_alto"]] = dlt.mean(), *np.percentile(bs, [2.5, 97.5])
    print(f"Walk-forward por semestres, {t.fecha.min():%Y-%m} a {t.fecha.max():%Y-%m}")
    print(tabla.round(4).to_string())
    salida = t[["fecha", "local", "visita", "resultado"]].copy()
    for k, v in pred.items():
        salida[[f"{k}_{c}" for c in "LEV"]] = v[ok]
    salida.to_csv(RAIZ / "data/gold/ml.csv", index=False)
    return tabla


if __name__ == "__main__":
    main()
