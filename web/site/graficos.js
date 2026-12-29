import { $ } from './util.js';

// ---------- gráficos de benchmarks ----------
const FAMILIES = [  // [nombre, clase de color]: orden fijo, del más antiguo al más nuevo
  ['Word2Vec', 's1'], ['RNN', 's2'], ['Self-attention', 's3'], ['Santiago', 's4'],
  ['Andes', 's5'], ['Ezeiza', 's6'], ['Florianópolis', 's7'], ['Biscay', 's8'], ['Schiphol', 's9'],
];
// forma por familia (segunda codificación además del color), trazos relativos al centro
const SHAPES = [
  'm-6,0a6,6 0 1,0 12,0a6,6 0 1,0 -12,0',   // círculo
  'm-5.5,-5.5h11v11h-11z',                  // cuadrado
  'm0,-7l6.5,11h-13z',                      // triángulo
  'm0,-7.5l7.5,7.5l-7.5,7.5l-7.5,-7.5z',    // rombo
  'm0,7l6.5,-11h-13z',                      // triángulo invertido
  'm-2.3,-7h4.6v4.7h4.7v4.6h-4.7v4.7h-4.6v-4.7h-4.7v-4.6h4.7z', // cruz
  'm0,-7.5l2.2,4.5l5,0.7l-3.6,3.5l0.9,5l-4.5,-2.4l-4.5,2.4l0.9,-5l-3.6,-3.5l5,-0.7z', // estrella
  'm-7,-3h14v6h-14z',                       // barra
  'm-6.5,-3.75l6.5,-3.75l6.5,3.75v7.5l-6.5,3.75l-6.5,-3.75z', // hexágono
];
const MARK_SCALE = 0.6;  // formas más chicas para no tapar la posición exacta del punto
const familyOf = m => { const f = FAMILIES.find(([n]) => n === m.family); return f && [f[0], f[0], f[1]]; };
const versionOf = m => m.version ?? 1;
const SVGNS = 'http://www.w3.org/2000/svg';
function nodoSvg(etiqueta, atributos) {
  const nodo = document.createElementNS(SVGNS, etiqueta);
  for (const [nombre, valor] of Object.entries(atributos)) nodo.setAttribute(nombre, valor);
  return nodo;
}
const crearSvg = (ancho, alto, titulo) => nodoSvg('svg', { viewBox: `0 0 ${ancho} ${alto}`, role: 'img', 'aria-label': titulo });
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');
let tipEl;
function tip(el, html) {
  el.addEventListener('pointerenter', () => { tipEl ??= document.body.appendChild(Object.assign(document.createElement('div'), { className: 'tip' })); tipEl.innerHTML = html; tipEl.hidden = false; });
  el.addEventListener('pointermove', e => { tipEl.style.left = e.clientX + 12 + 'px'; tipEl.style.top = e.clientY - 34 + 'px'; });
  el.addEventListener('pointerleave', () => { tipEl.hidden = true; });
}
const fmtP = p => p >= 1e6 ? `${p / 1e6}M` : `${p / 1e3}K`;
const niceMax = (v, step) => Math.ceil(v / step) * step;
// MoE (Schiphol v2): los gráficos usan los parámetros ACTIVOS (los que usa cada token = cómputo); los totales van como
// punto fantasma, para ver dónde se separan las dos curvas
const activeOf = m => m.active_params ?? m.params;
const millones = n => (n / 1e6).toFixed(1) + 'M';
const paramsText = m => m.active_params ? `${millones(m.active_params)} activos · ${millones(m.params)} totales` : `${millones(m.params)} params`;
const ghostMark = (shape, x, y) => `<path d="M0,0${shape}" transform="translate(${x},${y}) scale(${MARK_SCALE})" vector-effect="non-scaling-stroke" fill="var(--c)" fill-opacity=".15" stroke="var(--c)" stroke-opacity=".6" stroke-width="1" stroke-dasharray="2 2"/>`;
const ghostLink = (x1, x2, y) => `<line x1="${x1}" x2="${x2}" y1="${y}" y2="${y}" stroke="var(--c)" stroke-opacity=".4" stroke-width="1.5" stroke-dasharray="3 3"/>`;
// Intervalo de confianza del 95% de BLiMP en vocab (binomial: ±1.96·√(p(1−p)/n), n = pares en vocab de benchmarks.json),
// dibujado como bigote: diferencias que caben dentro de los bigotes pueden ser ruido
let BLIMP_N = null;
const ci95 = p => BLIMP_N ? 196 * Math.sqrt(p * (1 - p) / BLIMP_N) : 0;   // en puntos porcentuales
// interruptor de los bigotes (activados por defecto, se recuerda la elección): todos los gráficos comparten uno
const ciToggle = () => `<label class="ci-toggle"><input type="checkbox" class="ci-cb"${document.body.classList.contains('show-ci') ? ' checked' : ''}> intervalos de confianza (95%)</label>`;
function setCI(on) {
  document.body.classList.toggle('show-ci', on);
  document.querySelectorAll('.ci-cb').forEach(c => { c.checked = on; });
  try { localStorage.setItem('show-ci', on ? '1' : '0'); } catch {}
}
document.addEventListener('change', e => { if (e.target.classList?.contains('ci-cb')) setCI(e.target.checked); });
try { document.body.classList.toggle('show-ci', localStorage.getItem('show-ci') !== '0'); } catch { document.body.classList.add('show-ci'); }   // activados por defecto: son una advertencia
const blimpText = m => `${(100 * m.blimp_covered).toFixed(1)}%` + (BLIMP_N ? ` ± ${ci95(m.blimp_covered).toFixed(1)}` : '');
const whisker = (x, yLo, yHi) => `<g class="ci" stroke="var(--c)" stroke-opacity=".55" stroke-width="1.2"><line x1="${x}" x2="${x}" y1="${yLo}" y2="${yHi}"/>` +
  `<line x1="${x - 3}" x2="${x + 3}" y1="${yLo}" y2="${yLo}"/><line x1="${x - 3}" x2="${x + 3}" y1="${yHi}" y2="${yHi}"/></g>`;

// Zonas de hover (círculos transparentes): radio 14 salvo que choquen, entonces la mitad de la distancia al vecino
// más cercano (mínimo 4), y todas encima de las marcas: cada punto muestra su propio tooltip (Biscay v3 quedaba tapado por Schiphol v2)
function fitHits(svg) {
  const hs = [...svg.querySelectorAll('circle[fill="transparent"]')], xy = h => [+h.getAttribute('cx'), +h.getAttribute('cy')];
  for (const h of hs) {
    const [x, y] = xy(h);
    const d = Math.min(28, ...hs.filter(o => o !== h).map(o => { const [a, b] = xy(o); return Math.hypot(a - x, b - y); }));
    h.setAttribute('r', Math.max(4, d / 2));
    svg.appendChild(h);
  }
}

// Ejes de los gráficos de BLiMP en vocab según el tamaño. X: parámetros en escala log (lo habitual en scaling laws:
// Kaplan, Chinchilla); el rango incluye los totales (fantasmas) y los intervalos de confianza.
function escalasBlimp(models, { W, H, L, R, T, B }) {
  const tamanos = models.flatMap(m => [Math.log10(activeOf(m)), Math.log10(m.params)]);
  const puntajes = models.flatMap(m => [100 * m.blimp_covered - ci95(m.blimp_covered), 100 * m.blimp_covered + ci95(m.blimp_covered)]);
  const x0 = Math.floor(Math.min(...tamanos) * 2) / 2, x1 = Math.ceil(Math.max(...tamanos) * 2) / 2;
  const y0 = Math.floor(Math.min(...puntajes) / 5) * 5, y1 = niceMax(Math.max(...puntajes), 5);
  const Xp = p => L + (Math.log10(p) - x0) / (x1 - x0) * (W - L - R), Y = v => T + (y1 - v) / (y1 - y0) * (H - T - B);
  let ejes = '';
  for (let v = y0; v <= y1; v += 5) ejes += `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${v}%</text>`;
  for (let e = Math.ceil(x0); e <= x1; e++) for (const k of [1, 3]) {
    const p = k * 10 ** e;
    if (Math.log10(p) >= x0 && Math.log10(p) <= x1) ejes += `<text x="${Xp(p)}" y="${H - 12}" text-anchor="middle">${fmtP(p)}</text>`;
  }
  ejes += `<text x="${(W - R + L) / 2}" y="${H}" text-anchor="middle">parámetros (escala log)</text>`;
  return { Xp, X: m => Xp(activeOf(m)), Y, ejes };
}

function familyChart(box, models) {
  // Inteligencia por familia: BLiMP en vocab (el único examen que corren todos) según la versión.
  const W = 640, H = 420, L = 44, R = 150, T = 12, B = 44;
  const pts = models.filter(m => m.blimp_covered != null && familyOf(m));
  const { Xp, X, Y, ejes } = escalasBlimp(pts, { W, H, L, R, T, B });
  box.innerHTML = `<h3>Inteligencia por familia</h3><p class="note">BLiMP en vocab (% de pares gramaticales bien elegidos; azar = 50%) según el tamaño del modelo (parámetros activos; en MoE el punto fantasma son los totales); cada línea une las versiones de una familia en orden. Es el único examen que todos los modelos pueden hacer. ${ciToggle()}</p>`;
  const svg = crearSvg(W, H, 'BLiMP en vocab por versión de cada familia');
  svg.innerHTML = ejes;
  // etiquetas finales sin choques: ordenar por y y separar al menos 14px
  const labY = {};
  const ends = FAMILIES.map(([k]) => pts.filter(m => familyOf(m)[0] === k).sort((a, b) => versionOf(a) - versionOf(b)).at(-1))
    .filter(Boolean).map(m => [familyOf(m)[0], Y(100 * m.blimp_covered) + 4]).sort((a, b) => a[1] - b[1]);
  ends.forEach(([k, y], i) => { labY[k] = i ? Math.max(y, labY[ends[i - 1][0]] + 14) : y; });
  for (const [key, cls] of FAMILIES) {
    const name = key;
    const fam = pts.filter(m => familyOf(m)[0] === key).sort((a, b) => versionOf(a) - versionOf(b));
    if (!fam.length) continue;
    const grp = nodoSvg('g', { class: cls });
    const d = fam.map((m, i) => `${i ? 'L' : 'M'}${X(m)},${Y(100 * m.blimp_covered)}`).join('');
    let inner = `<path d="${d}" fill="none" stroke="var(--c)" stroke-width="2" stroke-linejoin="round"/>`;
    const last = fam.at(-1);
    inner += `<text class="val" x="${Xp(last.params) + 10}" y="${labY[key]}">${esc(name)} ${(100 * last.blimp_covered).toFixed(1)}%</text>`;
    grp.innerHTML = inner;
    fam.forEach((m, i) => {
      const e = ci95(m.blimp_covered), v = 100 * m.blimp_covered;
      if (e) grp.insertAdjacentHTML('beforeend', whisker(X(m), Y(v - e), Y(v + e)));
      if (m.active_params) {   // fantasma en los parámetros totales, unido al punto de los activos
        const sh = SHAPES[FAMILIES.findIndex(([k]) => k === key)], y = Y(100 * m.blimp_covered);
        grp.insertAdjacentHTML('beforeend', ghostLink(X(m), Xp(m.params), y) + ghostMark(sh, Xp(m.params), y));
        const gh = nodoSvg('circle', { cx: Xp(m.params), cy: y, r: 14, fill: 'transparent' });
        tip(gh, `<b>${esc(m.title)}</b> (parámetros totales)<br>${paramsText(m)}`); grp.appendChild(gh);
      }
      // versión más antigua chica y clarita → última grande y saturada, para leer la trayectoria de la familia
      const t = fam.length > 1 ? i / (fam.length - 1) : 1;
      const c = nodoSvg('path', {
        d: 'M0,0' + SHAPES[FAMILIES.findIndex(([k]) => k === key)],
        transform: `translate(${X(m)},${Y(100 * m.blimp_covered)}) scale(${MARK_SCALE * (0.5 + 0.7 * t)})`,
        fill: 'var(--c)', 'fill-opacity': fam.length > 1 ? 0.3 + 0.7 * t : 1,
        stroke: 'var(--c)', 'stroke-width': 1, 'vector-effect': 'non-scaling-stroke',
      });
      grp.appendChild(c);
      const hit = nodoSvg('circle', { cx: X(m), cy: Y(100 * m.blimp_covered), r: 14, fill: 'transparent' });
      tip(hit, `<b>${esc(m.title)}</b><br>BLiMP en vocab ${blimpText(m)} · ${paramsText(m)}`);
      grp.appendChild(hit);
    });
    svg.appendChild(grp);
  }
  fitHits(svg);
  box.appendChild(svg);
  box.insertAdjacentHTML('beforeend', '<div class="legend shapes">' + FAMILIES.map(([n, c], i) =>
    `<span class="${c}"><svg width="16" height="16" viewBox="0 0 16 16"><path d="M8,8${SHAPES[i]}" fill="var(--c)"/></svg>${n}</span>`).join('') + '</div>');
}

function barPanel(box, models, { title, note, key, fmt, zoom, minBetter }) {
  // Estilo "tarjeta de benchmark": una barra por modelo, color = familia, valor arriba.
  const ms = models.filter(m => m[key] != null && familyOf(m));
  if (!ms.length) return;
  const W = 640, H = 200, T = 18, B = 40, L = 6, gap = 2;
  const vals = ms.map(m => m[key]);
  const lo = zoom ?? 0, hi = Math.max(...vals);
  const bw = (W - 2 * L) / ms.length;
  const best = minBetter ? Math.min(...vals) : Math.max(...vals);
  let s = `<line class="grid" x1="0" x2="${W}" y1="${H - B}" y2="${H - B}"/>`;
  const el = document.createElement('div'); el.className = 'chart';
  el.innerHTML = `<h3>${title}</h3><p class="note">${note}</p>`;
  const svg = crearSvg(W, H, title);
  svg.innerHTML = s;
  ms.forEach((m, i) => {
    const v = m[key], h = Math.max(2, (v - lo) / (hi - lo || 1) * (H - T - B));
    const x = L + i * bw + gap / 2, w = bw - gap, y = H - B - h;
    const grp = nodoSvg('g', { class: familyOf(m)[2] });
    const r = Math.min(4, w / 2);
    grp.innerHTML = `<path d="M${x},${H - B}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${H - B}Z" fill="var(--c)" opacity="${v === best ? 1 : 0.55}"/>` +
      (v === best || ms.length <= 6 ? `<text class="val" x="${x + w / 2}" y="${y - 5}" text-anchor="middle">${fmt(v)}</text>` : '') +
      `<text x="${x + w / 2}" y="${H - B + 14}" text-anchor="middle">${esc(familyOf(m)[1].slice(0, 3))}</text>` +
      `<text x="${x + w / 2}" y="${H - B + 27}" text-anchor="middle">v${versionOf(m)}</text>`;
    const hit = nodoSvg('rect', { x: x, y: T, width: w, height: H - T - B, fill: 'transparent' });
    tip(hit, `<b>${esc(m.title)}</b><br>${title}: ${fmt(v)}`);
    grp.appendChild(hit);
    svg.appendChild(grp);
  });
  el.appendChild(svg);
  box.appendChild(el);
}

function roadmapChart(box, models) {
  // Mejor modelo de cada familia (BLiMP en vocab) vs parámetros (log).
  const best = FAMILIES.map(([k]) => models.filter(m => m.family === k && m.blimp_covered != null)
    .sort((a, b) => b.blimp_covered - a.blimp_covered)[0]).filter(Boolean);
  if (best.length < 2) return;
  const W = 640, H = 420;
  const { Xp, X, Y, ejes } = escalasBlimp(best, { W, H, L: 44, R: 90, T: 14, B: 44 });
  let g = ejes;
  // camino entre los mejores de cada familia por parámetros activos, y uno fantasma por los totales (se separan con MoE)
  const pathOf = pts => pts.map((p, i) => (i ? 'L' : 'M') + p).join('');
  if (best.some(m => m.active_params))
    g += `<path d="${pathOf(best.map(m => [Xp(m.params), Y(100 * m.blimp_covered)]))}" fill="none" stroke="var(--mute)" stroke-width="1.5" stroke-dasharray="4 4" opacity=".35"/>`;
  g += `<path d="${pathOf(best.map(m => [X(m), Y(100 * m.blimp_covered)]))}" fill="none" stroke="var(--mute)" stroke-width="1.5" opacity=".5"/>`;
  box.innerHTML = `<h3>Camino de los modelos</h3><p class="note">BLiMP en vocab del mejor modelo de cada familia según sus parámetros activos (los que usa cada token). Con MoE, el punto fantasma y la línea punteada son los parámetros totales. ${ciToggle()}</p>`;
  const svg = crearSvg(W, H, 'Mejor modelo de cada familia según su tamaño');
  svg.innerHTML = g;
  const add = (cls, shape, x, y, label, html, [dx, dy, anchor]) => {
    const grp = nodoSvg('g', { class: cls });
    grp.innerHTML = `<path d="M0,0${shape}" transform="translate(${x},${y}) scale(${MARK_SCALE})" vector-effect="non-scaling-stroke" fill="var(--c)" stroke="var(--card)" stroke-width="1.5"/>` +
      `<text class="val" x="${x + dx}" y="${y + dy}" text-anchor="${anchor}">${esc(label)}</text>`;
    const hit = nodoSvg('circle', { cx: x, cy: y, r: 14, fill: 'transparent' });
    tip(hit, html); grp.appendChild(hit); svg.appendChild(grp);
  };
  // etiqueta = familia (el modelo exacto va en el tooltip y la tabla); posición fija por familia para que no choquen
  const LABEL_POS = {
    'Word2Vec': [11, 4, 'start'], 'RNN': [11, 16, 'start'], 'Self-attention': [-11, -6, 'end'],
    'Santiago': [11, 12, 'start'], 'Andes': [-11, 4, 'end'], 'Ezeiza': [11, 14, 'start'], 'Florianópolis': [-11, -6, 'end'], 'Biscay': [11, 14, 'start'],
    'Schiphol': [11, -8, 'start'],
  };
  best.forEach(m => {
    const fi = FAMILIES.findIndex(([k]) => k === m.family);
    if (m.active_params) {
      const y = Y(100 * m.blimp_covered), grp = nodoSvg('g', { class: FAMILIES[fi][1] });
      grp.innerHTML = ghostLink(X(m), Xp(m.params), y) + ghostMark(SHAPES[fi], Xp(m.params), y);
      const gh = nodoSvg('circle', { cx: Xp(m.params), cy: y, r: 14, fill: 'transparent' });
      tip(gh, `<b>${esc(m.title)}</b> (parámetros totales)<br>${paramsText(m)}`); grp.appendChild(gh); svg.appendChild(grp);
    }
    const e = ci95(m.blimp_covered), v = 100 * m.blimp_covered;
    if (e) { const wg = nodoSvg('g', { class: FAMILIES[fi][1] }); wg.innerHTML = whisker(X(m), Y(v - e), Y(v + e)); svg.appendChild(wg); }
    add(FAMILIES[fi][1], SHAPES[fi], X(m), Y(100 * m.blimp_covered), m.family,
      `<b>${esc(m.title)}</b><br>BLiMP en vocab ${blimpText(m)} · ${paramsText(m)}`, LABEL_POS[m.family]);
  });
  fitHits(svg);
  box.appendChild(svg);
  $('#roadmap-table').innerHTML = '<thead><tr><th>Familia</th><th>Modelo</th><th>Params</th><th>BLiMP en vocab</th></tr></thead><tbody>' +
    best.map(m => `<tr><td>${esc(m.family)}</td><td>${esc(m.title)}</td><td>${m.active_params ? `${millones(m.active_params)} activos (${millones(m.params)} totales)` : millones(m.params)}</td><td>${(100 * m.blimp_covered).toFixed(1)}%</td></tr>`).join('') + '</tbody>';
  $('#roadmap').hidden = false;
}

function compressChart(box, models) {
  // Compresión en bytes por bit (= 1 / bits por byte; mayor es mejor) en texto que el modelo no vio: la métrica más fiel de "inteligencia" de un
  // modelo de lenguaje (Huang et al. 2024, Compression Represents Intelligence Linearly). Promedio de WikiText test y
  // FineWeb-Edu held-out para no favorecer a la familia que entrenó con uno de los dos. Solo modelos BPE (desde
  // Florianópolis): los de palabras no pueden puntuar todo el texto. Con ~1-2M bytes el intervalo de confianza es mínimo.
  const bpb = m => (m.test_bpb + m.fineweb_bpb) / 2, val = m => 1 / bpb(m);   // bytes por bit de los dos textos con igual peso
  const pts = models.filter(m => m.kind === 'bpe' && m.test_bpb != null && m.fineweb_bpb != null && familyOf(m));
  if (pts.length < 2) return;
  const W = 640, H = 420, L = 52, R = 150, T = 12, B = 44, Z = 1.6;   // pocos puntos: líneas y marcas Z veces más gruesas (zoom)
  const vs = pts.map(val), lxs = pts.flatMap(m => [Math.log10(activeOf(m)), Math.log10(m.params)]);
  const y0 = Math.floor(Math.min(...vs) * 40) / 40, y1 = Math.ceil(Math.max(...vs) * 40) / 40;   // eje ajustado a los datos
  const x0 = Math.floor(Math.min(...lxs) * 4) / 4, x1 = Math.ceil(Math.max(...lxs) * 4) / 4;
  const Xp = p => L + (Math.log10(p) - x0) / (x1 - x0) * (W - L - R), X = m => Xp(activeOf(m));
  const Y = v => T + (y1 - v) / (y1 - y0) * (H - T - B);
  let g = '';
  for (let v = y0; v <= y1 + 1e-9; v += 0.025) g += `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(3)}</text>`;
  for (let e = Math.ceil(x0); e <= x1; e++) for (const k of [1, 2, 5]) {
    const p = k * 10 ** e;
    if (Math.log10(p) >= x0 && Math.log10(p) <= x1) g += `<text x="${Xp(p)}" y="${H - 12}" text-anchor="middle">${fmtP(p)}</text>`;
  }
  g += `<text x="${(W - R + L) / 2}" y="${H}" text-anchor="middle">parámetros activos (escala log)</text>`;
  box.innerHTML = `<h3>Compresión: la métrica más fiel (desde Florianópolis)</h3><p class="note">Bytes por bit (= 1 / bits por byte: cuánto texto cabe en cada bit de predicción; mayor es mejor) en texto que ningún modelo vio: WikiText test y FineWeb-Edu held-out con igual peso, para no favorecer a la familia que entrenó con uno de los dos. Predecir bien es comprimir, y la compresión sigue casi en línea recta a la inteligencia medida en otros exámenes (Huang et al. 2024). Con millones de bytes, su error es mínimo. Solo modelos BPE: los de palabras no pueden puntuar todo el texto. Eje x: parámetros activos; con MoE, el punto fantasma son los totales.</p>`;
  const svg = crearSvg(W, H, 'Bytes por bit por versión de cada familia BPE');
  svg.innerHTML = g;
  for (const [key, cls] of FAMILIES) {
    const fam = pts.filter(m => m.family === key).sort((a, b) => versionOf(a) - versionOf(b));
    if (!fam.length) continue;
    const fi = FAMILIES.findIndex(([k]) => k === key), grp = nodoSvg('g', { class: cls });
    let inner = `<path d="${fam.map((m, i) => `${i ? 'L' : 'M'}${X(m)},${Y(val(m))}`).join('')}" fill="none" stroke="var(--c)" stroke-width="${2 * Z}" stroke-linejoin="round"/>`;
    const last = fam.at(-1);
    inner += `<text class="val" x="${Xp(last.params) + 14}" y="${Y(val(last)) + 4}">${esc(key)} ${val(last).toFixed(3)}</text>`;
    grp.innerHTML = inner;
    fam.forEach((m, i) => {
      const t = fam.length > 1 ? i / (fam.length - 1) : 1, y = Y(val(m));
      if (m.active_params) {   // fantasma en los parámetros totales, con su tooltip como en los otros gráficos
        grp.insertAdjacentHTML('beforeend', ghostLink(X(m), Xp(m.params), y) + ghostMark(SHAPES[fi], Xp(m.params), y));
        const gh = nodoSvg('circle', { cx: Xp(m.params), cy: y, r: 14, fill: 'transparent' });
        tip(gh, `<b>${esc(m.title)}</b> (parámetros totales)<br>${paramsText(m)}`); grp.appendChild(gh);
      }
      grp.insertAdjacentHTML('beforeend', `<path d="M0,0${SHAPES[fi]}" transform="translate(${X(m)},${y}) scale(${Z * MARK_SCALE * (0.5 + 0.7 * t)})" fill="var(--c)" fill-opacity="${0.3 + 0.7 * t}" stroke="var(--c)" stroke-width="1" vector-effect="non-scaling-stroke"/>`);
      if (fam.length > 1) {   // versión, para seguir la trayectoria: al lado con más aire, lejos de las líneas hacia los otros puntos
        const dirs = fam.filter(o => o !== m).map(o => Math.atan2(Y(val(o)) - y, X(o) - X(m)));
        const sides = [[Math.PI, X(m) - 13, y + 4, 'end'], [-Math.PI / 2, X(m), y - 12, 'middle'], [Math.PI / 2, X(m), y + 19, 'middle'], [0, X(m) + 13, y + 4, 'start']]
          .filter(([a, x]) => !(a === Math.PI && x - 14 < L + 6) && !(a === 0 && m === last));   // ni sobre el eje y ni sobre la etiqueta de la familia
        const room = a => Math.min(...dirs.map(d => Math.abs(Math.atan2(Math.sin(a - d), Math.cos(a - d)))));
        const [, lx, ly, anchor] = sides.reduce((b, c) => room(c[0]) > room(b[0]) + 1e-6 ? c : b);
        grp.insertAdjacentHTML('beforeend', `<text x="${lx}" y="${ly}" text-anchor="${anchor}" font-size="11">v${versionOf(m)}</text>`);
      }
      const hit = nodoSvg('circle', { cx: X(m), cy: y, r: 14, fill: 'transparent' });
      tip(hit, `<b>${esc(m.title)}</b><br>${val(m).toFixed(3)} bytes/bit (WikiText ${(1 / m.test_bpb).toFixed(3)} · FineWeb ${(1 / m.fineweb_bpb).toFixed(3)})<br>${paramsText(m)}`);
      grp.appendChild(hit);
    });
    svg.appendChild(grp);
  }
  fitHits(svg);
  box.appendChild(svg);
}

export function benchCharts(data) {
  BLIMP_N = data.datasets?.blimp?.covered ?? null;
  roadmapChart($('#chart-roadmap'), data.models);
  compressChart($('#chart-compress'), data.models);
  familyChart($('#chart-families'), data.models);
  const panels = $('#chart-panels');
  const pct = v => (100 * v).toFixed(1) + '%';
  barPanel(panels, data.models, { title: 'BLiMP en vocab', note: 'gramática; mayor es mejor (eje desde el azar, 50%)', key: 'blimp_covered', fmt: pct, zoom: 0.5 });
  barPanel(panels, data.models, { title: 'LAMBADA', note: 'última palabra exacta; mayor es mejor', key: 'lambada_acc', fmt: pct });
  if (data.models.some(m => m.fineweb_bytes_per_bit != null))
    barPanel(panels, data.models, { title: 'FineWeb-Edu held-out', note: 'bytes por bit en texto web educativo que ningún modelo vio (solo BPE); mayor es mejor (eje desde 0.6)', key: 'fineweb_bytes_per_bit', fmt: v => v.toFixed(3), zoom: 0.6 });
  if (data.models.some(m => m.commonsense != null))
    barPanel(panels, data.models, { title: 'Sentido común', note: 'promedio de HellaSwag, PIQA, ARC-Easy y SciQ normalizados por su azar: 0% = azar, 100% = todo bien (opción múltiple, formato lm-eval; solo BPE); mayor es mejor', key: 'commonsense', fmt: pct, zoom: Math.min(0, ...data.models.map(m => m.commonsense ?? 0)) });
  barPanel(panels, data.models, { title: 'WikiText-103 test', note: 'bytes por bit = 1 / bits por byte (solo BPE): cuánto texto cabe en cada bit de predicción; mayor es mejor (eje desde 0.6)', key: 'test_bytes_per_bit', fmt: v => v.toFixed(3), zoom: 0.6 });
}
