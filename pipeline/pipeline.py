"""Pipeline de datos de la Liga MX: football-data.co.uk -> bronze -> silver -> gold.

bronze  copia exacta del CSV descargado, una por fecha (no se sobrescribe)
silver  partidos limpios y tipados (Parquet)
gold    partidos con probabilidades implícitas de las casas de apuestas, sin margen (DuckDB)
"""
import argparse
import sys
import urllib.request
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

URL = "https://football-data.co.uk/new/MEX.csv"
RAIZ = Path(__file__).resolve().parents[1]
BRONZE = RAIZ / "data" / "bronze"
SILVER = RAIZ / "data" / "silver" / "partidos.parquet"
GOLD = RAIZ / "data" / "gold" / "partidos.csv"

# Nombres como se conocen en México (la fuente usa formas en inglés o abreviadas).
NOMBRES = {
    "Atl. San Luis": "Atlético de San Luis", "Club America": "América", "Club Leon": "León",
    "Club Tijuana": "Tijuana", "Guadalajara Chivas": "Chivas", "Juarez": "FC Juárez",
    "Queretaro": "Querétaro", "Tigres UANL": "Tigres", "UNAM Pumas": "Pumas",
    "Mazatlan FC": "Mazatlán", "Monarcas": "Morelia", "Dorados de Sinaloa": "Dorados",
}


def extraer(hoy: str) -> Path:
    """Descarga el CSV y lo guarda en bronze si cambió respecto a la última copia."""
    req = urllib.request.Request(URL, headers={"User-Agent": "liga-mx-match-predictor"})
    datos = urllib.request.urlopen(req, timeout=60).read()
    BRONZE.mkdir(parents=True, exist_ok=True)
    previas = sorted(BRONZE.glob("*.csv"))
    if previas and previas[-1].read_bytes() == datos:
        print("bronze: sin cambios")
        return previas[-1]
    destino = BRONZE / f"{hoy}.csv"
    if not destino.exists():  # bronze es inmutable
        destino.write_bytes(datos)
    print(f"bronze: {destino.name} ({len(datos) // 1024} KB)")
    return destino


def construir_silver(csv: Path) -> pd.DataFrame:
    d = pd.read_csv(csv, encoding="utf-8-sig").dropna(axis=1, how="all")
    s = pd.DataFrame({
        "fecha": pd.to_datetime(d["Date"], format="%d/%m/%Y"),
        "temporada": d["Season"],
        "local": d["Home"].str.strip().replace(NOMBRES),
        "visita": d["Away"].str.strip().replace(NOMBRES),
        "goles_local": d["HG"].astype("Int64"),
        "goles_visita": d["AG"].astype("Int64"),
        "momio_local": d["AvgCH"], "momio_empate": d["AvgCD"], "momio_visita": d["AvgCA"],
    })
    s = s.dropna(subset=["goles_local", "goles_visita"]).sort_values(["fecha", "local"], kind="stable")
    SILVER.parent.mkdir(parents=True, exist_ok=True)
    s.to_parquet(SILVER, index=False)
    return s


def construir_gold() -> pd.DataFrame:
    """Normaliza los momios: 1/momio sobre la suma quita el margen de la casa."""
    gold = duckdb.sql(f"""
        WITH p AS (
          SELECT *, 1/momio_local AS il, 1/momio_empate AS ie, 1/momio_visita AS iv
          FROM read_parquet('{SILVER.as_posix()}')
        )
        SELECT fecha, temporada, local, visita, goles_local, goles_visita,
               CASE WHEN goles_local > goles_visita THEN 'L'
                    WHEN goles_local = goles_visita THEN 'E' ELSE 'V' END AS resultado,
               round(il/(il+ie+iv), 4) AS p_casa_local,
               round(ie/(il+ie+iv), 4) AS p_casa_empate,
               round(iv/(il+ie+iv), 4) AS p_casa_visita
        FROM p ORDER BY fecha, local
    """).df()
    GOLD.parent.mkdir(parents=True, exist_ok=True)
    gold.to_csv(GOLD, index=False, date_format="%Y-%m-%d")
    return gold


def revisar(g: pd.DataFrame) -> list[str]:
    errores = []
    if g.duplicated(["fecha", "local", "visita"]).any():
        errores.append("partidos duplicados")
    if (g["local"] == g["visita"]).any():
        errores.append("un equipo juega contra sí mismo")
    if ((g["goles_local"] < 0) | (g["goles_visita"] < 0)).any():
        errores.append("goles negativos")
    suma = g[["p_casa_local", "p_casa_empate", "p_casa_visita"]].sum(axis=1).dropna()
    if ((suma - 1).abs() > 0.002).any():
        errores.append("probabilidades de la casa no suman 1")
    if len(g) < 4000:
        errores.append(f"muy pocos partidos: {len(g)}")
    return errores


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-red", action="store_true", help="usar la última copia de bronze")
    a = ap.parse_args(argv)
    csv = sorted(BRONZE.glob("*.csv"))[-1] if a.sin_red else extraer(date.today().isoformat())
    construir_silver(csv)
    g = construir_gold()
    errores = revisar(g)
    for e in errores:
        print("ERROR", e)
    print(f"gold: {len(g)} partidos, {g['fecha'].min().date()} a {g['fecha'].max().date()}")
    return 1 if errores else 0


if __name__ == "__main__":
    sys.exit(main())
