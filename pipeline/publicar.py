"""Corre el backtest, dibuja las gráficas y exporta el modelo actual a web/modelo.json."""
import json
import sys
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from backtest import COLS, comparar, predecir
from modelo import ajustar
from pipeline import GOLD, RAIZ

NARANJA, GRIS, GRIS_CLARO = "#D55E00", "#555555", "#B0B0B0"
FIG = RAIZ / "figures"


def estilo(ax, titulo, subtitulo):
    ax.set_title(titulo, loc="left", fontsize=14, fontweight="bold", pad=24)
    ax.text(0, 1.02, subtitulo, transform=ax.transAxes, fontsize=10, color=GRIS)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=GRIS)


def grafica_rps(pred):
    pred = pred.assign(anio=pred.fecha.dt.year)
    rps = pd.DataFrame({a: comparar(g).rps for a, g in pred.groupby("anio")}).T
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for col, color, ancho, nombre in [("base", GRIS_CLARO, 1.5, "Base (frecuencias)"),
                                      ("casas", GRIS, 1.5, "Casas de apuestas"),
                                      ("modelo", NARANJA, 3, "Modelo Dixon-Coles")]:
        ax.plot(rps.index, rps[col], color=color, lw=ancho)
        ax.text(rps.index[-1] + 0.15, rps[col].iloc[-1], nombre, color=color, va="center", fontsize=10,
                fontweight="bold" if col == "modelo" else "normal")
    ax.set_xlim(rps.index[0] - 0.3, rps.index[-1] + 2.6)
    ax.set_xticks(list(rps.index[::2]) + ([rps.index[-1]] if len(rps) % 2 == 0 else []))
    ax.set_ylabel("RPS (menor es mejor)", color=GRIS)
    estilo(ax, "El modelo le gana a la base todos los años; el mercado sigue arriba",
           "Error de pronóstico por año, partidos de la Liga MX 2016–2026 predichos sin ver el resultado")
    fig.tight_layout()
    fig.savefig(FIG / "01_rps_por_anio.png", dpi=150)


def grafica_calibracion(pred):
    fig, ax = plt.subplots(figsize=(7, 5.6))
    ax.plot([0, 1], [0, 1], color=GRIS_CLARO, lw=1, ls="--")
    y = (pred.resultado == "L").astype(float)
    for col, color, nombre in [("casa_local", GRIS, "Casas"), ("p_local", NARANJA, "Modelo")]:
        b = pd.cut(pred[col], [i / 10 for i in range(11)])
        t = pd.DataFrame({"p": pred[col], "y": y}).groupby(b, observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        t = t[t.n >= 30]
        ax.plot(t.p, t.y, "o-", color=color, lw=3 if col == "p_local" else 1.5, ms=5)
        ax.text(t.p.iloc[-1] + 0.02, t.y.iloc[-1], nombre, color=color, va="center", fontsize=10)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Probabilidad pronosticada de que gane el local", color=GRIS)
    ax.set_ylabel("Frecuencia observada", color=GRIS)
    estilo(ax, "Cuando dice 60 %, el local gana ~60 % de las veces", "Calibración por tramos de 10 puntos (mínimo 30 partidos)")
    fig.tight_layout()
    fig.savefig(FIG / "02_calibracion.png", dpi=150)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d = pd.read_csv(GOLD, parse_dates=["fecha"])
    pred = predecir(d, "2016-07-01")
    pred.to_csv(RAIZ / "data" / "gold" / "backtest.csv", index=False, date_format="%Y-%m-%d")
    tabla = comparar(pred)
    print(tabla.round(4).to_string())
    FIG.mkdir(exist_ok=True)
    grafica_rps(pred)
    grafica_calibracion(pred)

    hoy = pd.Timestamp(date.today())
    m = ajustar(d, hoy)
    actuales = sorted(set(d[d.temporada == d.temporada.max()].local))
    k = [m.equipos.index(e) for e in actuales]
    salida = {
        "actualizado": hoy.date().isoformat(),
        "ultimo_partido": d.fecha.max().date().isoformat(),
        "ventaja_local": round(m.ventaja_local, 4),
        "rho": round(m.rho, 4),
        "equipos": [{"nombre": e, "ataque": round(float(m.ataque[i]), 4), "defensa": round(float(m.defensa[i]), 4)}
                    for e, i in zip(actuales, k)],
        "backtest": {"desde": "2016-07-01", **{f: {c: round(float(v), 4) for c, v in tabla.loc[f].items()}
                                                for f in tabla.index}},
    }
    (RAIZ / "web" / "modelo.json").write_text(json.dumps(salida, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"modelo.json: {len(actuales)} equipos, ventaja local {m.ventaja_local:.3f}, rho {m.rho:.3f}")


if __name__ == "__main__":
    main()
