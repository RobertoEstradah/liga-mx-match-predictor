# Liga MX: modelo bayesiano dinámico con pipeline de datos

Probabilidades de resultado y de marcador para partidos de la Liga MX. Un pipeline semanal baja los resultados, un modelo bayesiano dinámico sigue la fuerza de ataque y defensa de cada equipo partido a partido, y un demo web calcula las probabilidades de cualquier partido.

**Demo:** https://liga-mx-match-predictor-web.vercel.app/

![Demo: Cruz Azul contra Toluca](figures/demo.jpg)

## Resultado

Para medirlo, predije los 3,472 partidos jugados desde julio de 2016 como si fuera en tiempo real: cada pronóstico solo ve partidos anteriores. Dixon-Coles, el modelo con el que empezó el proyecto, se reajusta cada 14 días y queda como referencia. Lo comparo contra los momios de cierre de las casas de apuestas (sin su margen) y contra una base que solo usa la frecuencia histórica de local, empate y visita.

| Pronóstico | RPS | Log-loss | Acierto |
|---|---|---|---|
| Casas de apuestas | 0.2068 | 1.013 | 49.6 % |
| **Modelo dinámico** | **0.2114** | **1.028** | **48.5 %** |
| Dixon-Coles (referencia) | 0.2128 | 1.040 | 48.6 % |
| Base (frecuencias) | 0.2261 | 1.071 | 44.9 % |

RPS (*ranked probability score*) es la métrica estándar para resultados ordenados; menor es mejor. El modelo le gana a la base todos los años y cubre el 76 % de la ventaja del mercado sobre la base (Dixon-Coles, 69 %), usando solo marcadores. El mercado además conoce lesiones, alineaciones y noticias.

![RPS por año](figures/01_rps_por_anio.png)

Las probabilidades están bien calibradas: cuando el modelo da 60 % al local, el local gana cerca del 60 % de las veces.

![Calibración](figures/02_calibracion.png)

## Cómo funciona

```mermaid
flowchart LR
  A[football-data.co.uk<br>CSV de la Liga MX] --> B[bronze<br>copia por fecha]
  B --> C[silver<br>Parquet tipado]
  C --> D[gold · DuckDB<br>resultado y momios sin margen]
  D --> E[Modelo dinámico<br>+ backtest]
  E --> F[web/modelo.json]
  F --> G[Demo en Vercel]
```

- **Datos** (`pipeline/pipeline.py`): 4,800+ partidos desde 2012 con resultado y momios promedio de cierre. Bronze guarda cada descarga sin sobrescribirla; silver limpia y tipa; gold quita el margen de las casas con DuckDB. Antes de publicar se revisan duplicados, goles negativos y que las probabilidades sumen 1.
- **Modelo** (`pipeline/dinamico.py`): bayesiano dinámico, descrito abajo en su experimento; es el que usa el demo.
- **Referencia** (`pipeline/modelo.py`): Dixon-Coles (1997). Los goles de cada equipo siguen una Poisson que depende de su ataque, la defensa rival y la ventaja de local; un parámetro corrige los marcadores bajos (0-0, 1-0, 0-1, 1-1). Usa cuatro años de partidos y cada uno pesa `exp(-0.003 × días)`, así que un partido de hace 231 días cuenta la mitad. El valor 0.003 se eligió con las temporadas 2014–2016, que no entran en la evaluación.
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

## Experimento: ¿machine learning sobre Dixon-Coles?

`pipeline/ml.py` prueba si un modelo de machine learning corrige a Dixon-Coles con variables que él no ve (`pipeline/variables.py`, calculadas solo con partidos anteriores; una prueba lo verifica):

- **pi-ratings** (Constantinou y Fenton, 2013): un rating de local y otro de visita por equipo, actualizados partido a partido.
- **Elo** con diferencia de goles.
- **Sede:** altitud del estadio (Toluca a 2,660 m, Pachuca a 2,400 m) y kilómetros que viaja la visita.
- **Descanso** de cada equipo.

Entran junto con las probabilidades de Dixon-Coles fuera de muestra; los momios nunca son variable. Walk-forward por semestres, 2,807 partidos de julio de 2018 a diciembre de 2026:

| Pronóstico | RPS | Log-loss | ΔRPS vs Dixon-Coles (IC 95 %) |
|---|---|---|---|
| Casas de apuestas | 0.2056 | 1.007 | |
| Logística: Dixon-Coles + pi-ratings | 0.2104 | 1.022 | −0.0015 (−0.0031 a +0.0001) |
| Logística: Dixon-Coles + todas | 0.2106 | 1.024 | −0.0012 (−0.0031 a +0.0007) |
| **Dixon-Coles** | **0.2118** | **1.034** | |
| LightGBM: Dixon-Coles + todas | 0.2138 | 1.039 | +0.0020 (−0.0005 a +0.0044) |

Lo que sale:

- **LightGBM empeora.** Con unos 2,800 partidos para entrenar y tres resultados posibles, los árboles aprenden ruido.
- **Los pi-ratings son lo único que aporta**, y poco: cerrarían una cuarta parte de la distancia a las casas, pero el intervalo todavía toca el cero. Altitud, viaje y descanso no mueven el resultado.
- **Por eso no se agregó al demo.** Un cambio que no se distingue del azar no justifica un modelo más difícil de explicar.

## Experimento: modelo bayesiano dinámico

Como los pi-ratings apuntaban a que la fuerza de los equipos cambia más rápido de lo que Dixon-Coles supone, `pipeline/dinamico.py` deja que el ataque y la defensa de cada equipo den un paseo aleatorio en el tiempo (estilo Koopman y Lit, 2015). Es un modelo de estado: una normal sobre todas las fuerzas, que crece en incertidumbre entre fechas y se actualiza tras cada partido con un filtro de Kalman extendido para observaciones Poisson. No hay reajustes: pronostica cada partido con lo anterior y luego aprende de él. El único parámetro (q, cuánto cambia una fuerza por día) se eligió con 2014–2016.

En los mismos 3,472 partidos del backtest:

| Pronóstico | RPS | Log-loss | Brier |
|---|---|---|---|
| Casas de apuestas | 0.2068 | 1.013 | 0.607 |
| **Dinámico** | **0.2114** | **1.028** | **0.617** |
| Dixon-Coles | 0.2128 | 1.041 | 0.620 |

- Mejora el RPS en 0.0014 (IC 95 %: 0.0007 a 0.0022): esta vez el intervalo no toca el cero. Gana en 9 de 11 años.
- Cubre el 76 % de la ventaja de las casas sobre la base (Dixon-Coles, 69 %).
- Usar las fuerzas promedio da el mismo RPS (0.2113) que promediar sobre su incertidumbre, así que el demo lo usa con el mismo cálculo de siempre. **Desde el 13 de diciembre de 2026 es el modelo del demo.**

## Límites

- Solo usa marcadores: no sabe de lesiones, alineaciones, cambios de técnico ni calendario.
- Un equipo recién llegado no tiene historia; esos partidos (13 desde 2016) quedan fuera del backtest.
- Trata igual la fase regular y la liguilla.

Datos: [football-data.co.uk](https://football-data.co.uk/mexico.php).

---

Roberto Estrada · [Portafolio](https://robertoestradah.github.io/Portafolio/) · [GitHub](https://github.com/RobertoEstradah)
