# Liga MX: modelo Dixon-Coles con pipeline de datos

Probabilidades de resultado y de marcador para partidos de la Liga MX. Un pipeline semanal baja los resultados, un modelo Dixon-Coles estima la fuerza de ataque y defensa de cada equipo, y un demo web calcula las probabilidades de cualquier partido.

**Demo:** https://liga-mx-match-predictor-web.vercel.app/

![Demo: Cruz Azul contra Toluca](figures/demo.jpg)

## Resultado

Para medirlo, predije los 3,472 partidos jugados desde julio de 2016 como si fuera en tiempo real: el modelo se reajusta cada 14 días y solo ve partidos anteriores. Lo comparo contra los momios de cierre de las casas de apuestas (sin su margen) y contra una base que solo usa la frecuencia histórica de local, empate y visita.

| Pronóstico | RPS | Log-loss | Acierto |
|---|---|---|---|
| Casas de apuestas | 0.2068 | 1.013 | 49.6 % |
| **Modelo Dixon-Coles** | **0.2128** | **1.040** | **48.6 %** |
| Base (frecuencias) | 0.2261 | 1.071 | 44.9 % |

RPS (*ranked probability score*) es la métrica estándar para resultados ordenados; menor es mejor. El modelo le gana a la base todos los años y cubre el 69 % de la ventaja del mercado sobre la base, usando solo marcadores. El mercado además conoce lesiones, alineaciones y noticias.

![RPS por año](figures/01_rps_por_anio.png)

Las probabilidades están bien calibradas: cuando el modelo da 60 % al local, el local gana cerca del 60 % de las veces.

![Calibración](figures/02_calibracion.png)

## Cómo funciona

```mermaid
flowchart LR
  A[football-data.co.uk<br>CSV de la Liga MX] --> B[bronze<br>copia por fecha]
  B --> C[silver<br>Parquet tipado]
  C --> D[gold · DuckDB<br>resultado y momios sin margen]
  D --> E[Dixon-Coles<br>+ backtest]
  E --> F[web/modelo.json]
  F --> G[Demo en Vercel]
```

- **Datos** (`pipeline/pipeline.py`): 4,800+ partidos desde 2012 con resultado y momios promedio de cierre. Bronze guarda cada descarga sin sobrescribirla; silver limpia y tipa; gold quita el margen de las casas con DuckDB. Antes de publicar se revisan duplicados, goles negativos y que las probabilidades sumen 1.
- **Modelo** (`pipeline/modelo.py`): Dixon-Coles (1997). Los goles de cada equipo siguen una Poisson que depende de su ataque, la defensa rival y la ventaja de local; un parámetro corrige los marcadores bajos (0-0, 1-0, 0-1, 1-1). Usa cuatro años de partidos y cada uno pesa `exp(-0.003 × días)`, así que un partido de hace 231 días cuenta la mitad. El valor 0.003 se eligió con las temporadas 2014–2016, que no entran en la evaluación.
- **Backtest** (`pipeline/backtest.py`): walk-forward con reajuste cada 14 días; RPS, log-loss, Brier y acierto.
- **Demo** (`web/`): HTML, CSS y JavaScript sin dependencias. Hace en el navegador el mismo cálculo que Python (una prueba lo verifica), así que no necesita servidor.
- **Automatización** (`.github/workflows/actualizar.yml`): cada lunes corre las pruebas, el pipeline y el modelo; si hay partidos nuevos hace commit y Vercel publica el demo.

## Correrlo

```bash
pip install -r requirements.txt
python pipeline/pipeline.py     # descarga y construye bronze, silver y gold
python pipeline/publicar.py     # backtest, gráficas y web/modelo.json
python -m pytest -q             # pruebas (la de JavaScript necesita Node)
python -m http.server 8000 --directory web
```

## Límites

- Solo usa marcadores: no sabe de lesiones, alineaciones, cambios de técnico ni calendario.
- Un equipo recién llegado no tiene historia; esos partidos (13 desde 2016) quedan fuera del backtest.
- Trata igual la fase regular y la liguilla.

Datos: [football-data.co.uk](https://football-data.co.uk/mexico.php).

---

Roberto Estrada · [Portafolio](https://robertoestradah.github.io/Portafolio/) · [GitHub](https://github.com/RobertoEstradah)
