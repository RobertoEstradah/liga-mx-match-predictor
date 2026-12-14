// Trama de puntos (halftone) detrás del inicio: un campo suave que se mueve despacio y se imprime como puntos.
// Con movimiento reducido se dibuja un solo cuadro; fuera de pantalla o con la pestaña oculta no dibuja.
(() => {
  const c = document.getElementById('trama'), g = c.getContext('2d');
  const quieto = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const PASO = 12;
  let tinta;  // --trama del tema activo: stone-600 en claro, graphite-400 en oscuro
  const leer = () => { tinta = getComputedStyle(document.documentElement).getPropertyValue('--trama').trim(); };
  leer();
  let w, h, visible = true, ultimo = 0;
  const medir = () => {
    const r = devicePixelRatio || 1;
    w = c.clientWidth; h = c.clientHeight;
    c.width = w * r; c.height = h * r; g.setTransform(r, 0, 0, r, 0, 0);
  };
  const campo = (x, y, t) =>
    .5 + .25 * Math.sin(x * .0042 + t * .21) * Math.cos(y * .006 - t * .17)
       + .25 * Math.sin((x + y) * .0031 - t * .13 + Math.sin(y * .004 + t * .1));
  // donde va el texto (columna izquierda en escritorio, todo en celular) la trama baja para no estorbar la lectura
  const libre = x => w < 900 ? .45 : .3 + .7 * Math.min(1, Math.max(0, (x / w - .38) / .3));
  const dibujar = t => {
    g.clearRect(0, 0, w, h);
    g.fillStyle = `rgb(${tinta})`;
    for (let y = PASO / 2; y < h; y += PASO) {
      const fila = (Math.round(y / PASO) % 2) * PASO / 2;  // trama a 45°
      for (let x = PASO / 2 + fila; x < w; x += PASO) {
        const k = libre(x), v = campo(x, y, t) * k, r = PASO * .42 * v * v;
        if (r < .35) continue;
        g.globalAlpha = .1 + .25 * v;  // v ya viene atenuada donde va el texto
        g.beginPath(); g.arc(x, y, r, 0, 6.283); g.fill();
      }
    }
  };
  const bucle = ms => {
    if (visible && !document.hidden && ms - ultimo > 33) { dibujar(ms / 1000); ultimo = ms; }
    requestAnimationFrame(bucle);
  };
  medir();
  addEventListener('resize', () => { medir(); if (quieto) dibujar(0); });
  new MutationObserver(() => { leer(); if (quieto) dibujar(0); }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  if (quieto) return dibujar(0);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(c);
  requestAnimationFrame(bucle);
})();
