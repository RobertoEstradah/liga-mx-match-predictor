"""Modelo Dixon-Coles (1997) con decaimiento temporal.

Goles del local  ~ Poisson(exp(ataque_local + defensa_visita + ventaja_local))
Goles de visita  ~ Poisson(exp(ataque_visita + defensa_local))
rho corrige los marcadores bajos (0-0, 1-0, 0-1, 1-1), que el Poisson independiente subestima.
Cada partido pesa exp(-xi * días de antigüedad).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

MAX_GOLES = 10


@dataclass
class Modelo:
    equipos: list[str]
    ataque: np.ndarray
    defensa: np.ndarray
    ventaja_local: float
    rho: float

    def marcadores(self, local: str, visita: str) -> np.ndarray:
        """Matriz P[i, j] = probabilidad de que el local anote i y la visita j."""
        i, j = self.equipos.index(local), self.equipos.index(visita)
        lam = np.exp(self.ataque[i] + self.defensa[j] + self.ventaja_local)
        mu = np.exp(self.ataque[j] + self.defensa[i])
        g = np.arange(MAX_GOLES + 1)
        p = np.outer(np.exp(g * np.log(lam) - lam - gammaln(g + 1)),
                     np.exp(g * np.log(mu) - mu - gammaln(g + 1)))
        p[0, 0] *= 1 - lam * mu * self.rho
        p[0, 1] *= 1 + lam * self.rho
        p[1, 0] *= 1 + mu * self.rho
        p[1, 1] *= 1 - self.rho
        return p / p.sum()

    def resultado(self, local: str, visita: str) -> tuple[float, float, float]:
        p = self.marcadores(local, visita)
        return float(np.tril(p, -1).sum()), float(np.trace(p)), float(np.triu(p, 1).sum())


def _tau(x, y, lam, mu, rho):
    t = np.ones_like(lam)
    t = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lam * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + mu * rho, t)
    return np.where((x == 1) & (y == 1), 1 - rho, t)


def ajustar(partidos: pd.DataFrame, hasta: pd.Timestamp, xi: float = 0.003, anios: float = 4) -> Modelo:
    """Ajusta con los partidos anteriores a `hasta` (máximo `anios` hacia atrás)."""
    d = partidos[(partidos.fecha < hasta) & (partidos.fecha >= hasta - pd.Timedelta(days=365 * anios))]
    equipos = sorted(set(d.local) | set(d.visita))
    n = len(equipos)
    pos = {e: k for k, e in enumerate(equipos)}
    h = d.local.map(pos).to_numpy()
    a = d.visita.map(pos).to_numpy()
    x = d.goles_local.to_numpy(float)
    y = d.goles_visita.to_numpy(float)
    w = np.exp(-xi * (hasta - d.fecha).dt.days.to_numpy())
    cte = gammaln(x + 1) + gammaln(y + 1)

    def desempacar(t):
        ataque = np.append(t[:n - 1], -t[:n - 1].sum())  # suma de ataques = 0 (identificabilidad)
        return ataque, t[n - 1:2 * n - 1], t[-2], t[-1]

    def nll(t):
        ataque, defensa, ventaja, rho = desempacar(t)
        lam = np.exp(ataque[h] + defensa[a] + ventaja)
        mu = np.exp(ataque[a] + defensa[h])
        tau = np.clip(_tau(x, y, lam, mu, rho), 1e-10, None)
        ll = np.log(tau) + x * np.log(lam) - lam + y * np.log(mu) - mu - cte
        return -(w * ll).sum()

    t0 = np.concatenate([np.zeros(n - 1), np.zeros(n), [0.25, -0.05]])
    cotas = [(None, None)] * (2 * n - 1) + [(None, None), (-0.3, 0.3)]
    r = minimize(nll, t0, method="L-BFGS-B", bounds=cotas)
    ataque, defensa, ventaja, rho = desempacar(r.x)
    return Modelo(equipos, ataque, defensa, float(ventaja), float(rho))
