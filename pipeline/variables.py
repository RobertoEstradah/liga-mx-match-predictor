"""Variables de contexto para cada partido, calculadas solo con lo ocurrido antes del partido.

pi-ratings  Constantinou y Fenton (2013): un rating de local y otro de visita por equipo, en escala de goles.
Elo         con multiplicador por diferencia de goles y ventaja de local.
Sede        altitud del estadio del local y distancia que viaja la visita.
Descanso    días desde el partido anterior de cada equipo (tope 30).
"""
import numpy as np
import pandas as pd

# Altitud (m) y coordenadas aproximadas de la ciudad donde juega de local cada equipo en el periodo de los datos.
SEDES = {
    "América": (2240, 19.30, -99.15), "Cruz Azul": (2240, 19.38, -99.18), "Pumas": (2240, 19.33, -99.19),
    "Atlante": (10, 21.16, -86.85),  # Cancún, en Liga MX hasta 2014
    "Atlas": (1566, 20.67, -103.33), "Chivas": (1600, 20.68, -103.46), "Leones Negros": (1566, 20.67, -103.35),
    "Atlético de San Luis": (1860, 22.15, -100.98), "Chiapas": (522, 16.75, -93.12), "Dorados": (54, 24.80, -107.39),
    "FC Juárez": (1140, 31.69, -106.42), "León": (1815, 21.12, -101.68), "Lobos BUAP": (2135, 19.04, -98.20),
    "Puebla": (2135, 19.08, -98.17), "Mazatlán": (10, 23.24, -106.41), "Monterrey": (540, 25.67, -100.24),
    "Tigres": (512, 25.72, -100.31), "Morelia": (1920, 19.70, -101.19), "Necaxa": (1888, 21.88, -102.29),
    "Pachuca": (2400, 20.10, -98.76), "Querétaro": (1820, 20.58, -100.37), "Santos Laguna": (1120, 25.54, -103.41),
    "Tijuana": (100, 32.51, -117.01), "Toluca": (2660, 19.29, -99.67), "Veracruz": (10, 19.17, -96.13),
}

LAMBDA, GAMMA = 0.035, 0.7   # pi-ratings: tasa de aprendizaje y cuánto pasa del rating de local al de visita
K_ELO, H_ELO = 20, 60        # Elo: paso y ventaja de local en puntos


def _km(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (a[1], a[2], b[1], b[2]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(h))


def _goles(r):  # rating pi -> diferencia de goles esperada
    return np.sign(r) * (10 ** (abs(r) / 3) - 1)


def calcular(partidos: pd.DataFrame) -> pd.DataFrame:
    falta = set(partidos.local) - set(SEDES)
    if falta:
        raise ValueError(f"Equipos sin sede en variables.SEDES: {sorted(falta)}")
    pi_h, pi_a, elo, ultimo = {}, {}, {}, {}
    filas = []
    for r in partidos.sort_values("fecha").itertuples():
        l, v, f = r.local, r.visita, pd.Timestamp(r.fecha)
        hl, av = pi_h.get(l, 0.0), pi_a.get(v, 0.0)
        el, ev = elo.get(l, 1500.0), elo.get(v, 1500.0)
        sl, sv = SEDES[l], SEDES[v]
        filas.append({
            "fecha": r.fecha, "local": l, "visita": v,
            "pi_local": hl, "pi_visita": av, "pi_dif": _goles(hl) - _goles(av),
            "elo_dif": el + H_ELO - ev,
            "altitud": sl[0], "altitud_dif": sl[0] - sv[0], "viaje_km": _km(sl, sv),
            "descanso_local": min(30, (f - ultimo[l]).days) if l in ultimo else 30,
            "descanso_visita": min(30, (f - ultimo[v]).days) if v in ultimo else 30,
        })
        # actualizar después del partido
        g = r.goles_local - r.goles_visita
        e = g - (_goles(hl) - _goles(av))
        psi = np.sign(e) * 3 * np.log10(1 + abs(e))
        pi_h[l] = hl + psi * LAMBDA
        pi_a[l] = pi_a.get(l, 0.0) + psi * LAMBDA * GAMMA
        pi_a[v] = av - psi * LAMBDA
        pi_h[v] = pi_h.get(v, 0.0) - psi * LAMBDA * GAMMA
        esperado = 1 / (1 + 10 ** (-(el + H_ELO - ev) / 400))
        real = 1.0 if g > 0 else 0.5 if g == 0 else 0.0
        paso = K_ELO * (1 + np.log1p(abs(g))) * (real - esperado)
        elo[l], elo[v] = el + paso, ev - paso
        ultimo[l] = ultimo[v] = f
    return pd.DataFrame(filas)
