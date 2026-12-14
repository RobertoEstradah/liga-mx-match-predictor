# Guion del video (≈30 s, sin audio, 16:9 1920×1080)

Muestra el método, no los números de la semana, para que no caduque. Paleta Stone, Schibsted Grotesk para texto e IBM Plex Mono para cifras. El naranja `#D55E00` solo marca al equipo local.

| Tiempo | Escena | En pantalla | Texto |
|---|---|---|---|
| 0–3 s | Apertura | Fondo stone-200, titular que entra letra a letra | **¿Quién gana?** · Liga MX desde 2012 |
| 3–8 s | Datos | Filas de resultados reales cayendo (fecha, local, marcador, visita) y se apilan en tres capas: bronze → silver → gold | Más de 4,800 partidos · football-data.co.uk → DuckDB |
| 8–14 s | Modelo | Cada equipo se vuelve dos barras: ataque y defensa. Se ordenan en un ranking; aparece una flecha "+ ventaja de local" | Cada equipo: cuánto anota y cuánto recibe |
| 14–19 s | Partido | Cruz Azul vs Toluca. La matriz 6×6 de marcadores se enciende celda por celda y se suma en la barra local / empate / visita | Todos los marcadores posibles → una probabilidad |
| 19–25 s | Prueba | Tres barras de error (RPS) que crecen: base histórica, este modelo, casas de apuestas | Probado en 3,472 partidos sin ver el resultado |
| 25–30 s | Cierre | Punto que late + fecha; URL del demo | Se reentrena cada lunes · liga-mx-match-predictor-web.vercel.app |

## Cortes

- **Demo y README:** el video completo, en bucle.
- **Tarjeta del portafolio:** 14–19 s (matriz → barra). Empieza y termina en la tarjeta del partido, así el bucle no salta.
- **Imagen fija (poster):** el último cuadro de la escena "Partido".

## Material

- Resultados para la escena "Datos": `data/gold/partidos.csv`.
- Ataque, defensa y ventaja de local: `web/modelo.json`.
- Matriz y probabilidades de Cruz Azul vs Toluca: el demo en vivo.
- Valores RPS: el bloque `backtest` de `web/modelo.json`.

Exportar en MP4 H.264, máximo 2 MB para la web y 1 MB para el corte de la tarjeta.
