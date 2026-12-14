// Probabilidades en el navegador con la fórmula de pipeline/modelo.py; las fuerzas vienen del modelo dinámico (pipeline/dinamico.py).
const MAX_GOLES = 10;

function poisson(lam) {
  const p = [Math.exp(-lam)];
  for (let k = 1; k <= MAX_GOLES; k++) p.push(p[k - 1] * lam / k);
  return p;
}

function marcadores(m, local, visita) {
  const L = m.equipos.find(e => e.nombre === local);
  const V = m.equipos.find(e => e.nombre === visita);
  const lam = Math.exp(L.ataque + V.defensa + m.ventaja_local);
  const mu = Math.exp(V.ataque + L.defensa);
  const pl = poisson(lam), pv = poisson(mu), r = m.rho;
  const p = pl.map(a => pv.map(b => a * b));
  p[0][0] *= 1 - lam * mu * r;
  p[0][1] *= 1 + lam * r;
  p[1][0] *= 1 + mu * r;
  p[1][1] *= 1 - r;
  const total = p.flat().reduce((s, x) => s + x, 0);
  return { p: p.map(f => f.map(x => x / total)), lam, mu };
}

function resultado(p) {
  let l = 0, e = 0, v = 0;
  p.forEach((f, i) => f.forEach((x, j) => { if (i > j) l += x; else if (i === j) e += x; else v += x; }));
  return [l, e, v];
}

if (typeof module !== 'undefined') module.exports = { marcadores, resultado };

if (typeof document !== 'undefined') (async () => {
  const m = await (await fetch('modelo.json')).json();
  const $ = id => document.getElementById(id);
  const pct = x => (100 * x).toFixed(0) + '\u202F%';  // espacio fino: en mono el normal se ve hueco
  const nombres = m.equipos.map(e => e.nombre);
  const fuerza = e => e.ataque - e.defensa;
  const orden = [...m.equipos].sort((a, b) => fuerza(b) - fuerza(a));

  for (const id of ['local', 'visita']) {
    $(id).innerHTML = nombres.map(n => `<option>${n}</option>`).join('');
  }
  $('local').value = orden[0].nombre;
  $('visita').value = orden[1].nombre;

  function pintar() {
    const local = $('local').value, visita = $('visita').value;
    if (local === visita) {
      $('resultado').innerHTML = '<p class="aviso">Elige dos equipos distintos.</p>';
      $('detalle').innerHTML = '';
      return;
    }
    const { p, lam, mu } = marcadores(m, local, visita);
    const [l, e, v] = resultado(p);
    const top = p.flatMap((f, i) => f.map((x, j) => [x, i, j])).sort((a, b) => b[0] - a[0]).slice(0, 5);
    const max = top[0][0];
    const celdas = ['<div></div>', ...[0, 1, 2, 3, 4, 5].map(j => `<div class="num-eje">${j}</div>`)];
    for (let i = 0; i <= 5; i++) for (let j = 0; j <= 5; j++) {
      if (j === 0) celdas.push(`<div class="num-eje">${i}</div>`);
      celdas.push(`<div class="celda${p[i][j] / max > .55 ? ' fuerte' : ''}" style="--a:${(p[i][j] / max).toFixed(3)}" title="${i}-${j}: ${(100 * p[i][j]).toFixed(1)}\u202F%">${(100 * p[i][j]).toFixed(0)}</div>`);
    }
    $('resultado').innerHTML = `
      <div class="barra" role="img" aria-label="${local} ${pct(l)}, empate ${pct(e)}, ${visita} ${pct(v)}">
        <span class="b-local" style="flex:${l}"></span><span class="b-empate" style="flex:${e}"></span><span class="b-visita" style="flex:${v}"></span>
      </div>
      <div class="probs">
        <div><strong>${pct(l)}</strong><span>gana ${local}</span></div>
        <div><strong>${pct(e)}</strong><span>empate</span></div>
        <div><strong>${pct(v)}</strong><span>gana ${visita}</span></div>
      </div>
      <p class="xg">Goles esperados <strong>${lam.toFixed(2)}</strong> – <strong>${mu.toFixed(2)}</strong></p>
      <a class="ver-detalle" href="#detalle-sec">Ver marcadores ↓</a>`;
    $('detalle').innerHTML = `
      <div class="dos">
        <div>
          <h3>Marcadores más probables</h3>
          <ol class="top">${top.map(([x, i, j]) => `<li><span>${i} – ${j}</span><span>${(100 * x).toFixed(1)}\u202F%</span></li>`).join('')}</ol>
        </div>
        <div>
          <h3>Probabilidad de cada marcador (%)</h3>
          <div class="matriz" aria-hidden="true">
            <div class="eje-v">${local} →</div><div class="eje-h">${visita} →</div>
            <div class="rejilla">${celdas.join('')}</div>
          </div>
        </div>
      </div>`;
  }

  $('local').onchange = $('visita').onchange = pintar;
  $('cambiar').onclick = () => { [$('local').value, $('visita').value] = [$('visita').value, $('local').value]; pintar(); };
  pintar();

  const media = k => m.equipos.reduce((s, e) => s + e[k], 0) / m.equipos.length;
  const pa = media('ataque'), pd = media('defensa');
  $('ranking').innerHTML = orden.map((e, k) => `
    <tr><td>${k + 1}</td><td>${e.nombre}</td>
    <td class="num">${Math.exp(e.ataque - pa).toFixed(2)}</td>
    <td class="num">${Math.exp(e.defensa - pd).toFixed(2)}</td></tr>`).join('');

  const b = m.backtest;
  $('backtest').innerHTML = [['Casas de apuestas', b.casas], ['Este modelo', b.modelo], ...(b.dixon_coles ? [['Dixon-Coles (referencia)', b.dixon_coles]] : []), ['Base (frecuencias)', b.base]]
    .map(([n, x]) => `<tr${n === 'Este modelo' ? ' class="yo"' : ''}><td>${n}</td><td class="num">${x.rps.toFixed(4)}</td><td class="num">${x.log_loss.toFixed(3)}</td><td class="num">${pct(x.acierto)}</td></tr>`).join('');
  const n = b.modelo.partidos.toLocaleString('es-MX');
  const brecha = pct((b.base.rps - b.modelo.rps) / (b.base.rps - b.casas.rps));
  const fecha = new Date(m.ultimo_partido + 'T12:00:00Z').toLocaleDateString('es-MX', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
  document.querySelectorAll('.n-partidos').forEach(x => x.textContent = n);
  document.querySelectorAll('.brecha').forEach(x => x.textContent = brecha);
  document.querySelectorAll('.actualizado').forEach(x => x.textContent = fecha);
  $('k-rps').textContent = b.modelo.rps.toFixed(3);
  $('k-casas').textContent = b.casas.rps.toFixed(3);
  $('k-base').textContent = b.base.rps.toFixed(3);
})();
