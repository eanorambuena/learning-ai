import { ByteLevelBPE } from './bpe.js';

const tf = window.tf;
const $ = s => document.querySelector(s);
const STRIP = new Set('.,;:!?()[]"\'-0123456789');
const loaded = new Map();   // id -> { meta, model, encode, decode }
let metas = [];
let running = false;

function stripWord(w) {
  let a = 0, b = w.length;
  while (a < b && STRIP.has(w[a])) a++;
  while (b > a && STRIP.has(w[b - 1])) b--;
  return w.slice(a, b);
}

// Promesa por modelo: precarga en segundo plano y "Generar" comparten la misma descarga (nunca se baja dos veces).
function load(meta) {
  if (!loaded.has(meta.id)) {
    const p = loadModel(meta).catch(e => { loaded.delete(meta.id); throw e; });
    loaded.set(meta.id, p);
  }
  return loaded.get(meta.id);
}

function setLoadState(meta, text) {
  const el = document.getElementById(`state-${meta.id}`);
  if (el) el.textContent = text;
}

// Precarga en segundo plano, en pausa mientras se genera: primero los modelos marcados (los que el usuario va a
// usar), después el resto; dentro de cada grupo, del más nuevo al más viejo (models.json va del más viejo al más
// nuevo, y los nuevos son los más pesados): el bueno empieza a bajar de inmediato y los chicos van al final.
// Cuánto precargar según la conexión (Network Information API):
// - ahorro de datos o 2G/3G: nada (cada modelo se baja al apretar Generar; Schiphol v2 pesa ~350 MB);
// - rápida (≥ 10 Mbps): todos, de a 3;
// - lenta o desconocida (Safari, Firefox no informan la velocidad): solo los marcados, de a uno.
function prefetchPlan() {
  const c = navigator.connection;
  if (c?.saveData || /(^|-)[23]g$/.test(c?.effectiveType || '')) return { all: false, workers: 0 };
  if (c?.downlink >= 10) return { all: true, workers: 3 };
  return { all: false, workers: 1 };
}

// Solo en la pestaña Lenguaje: bajar y compilar cientos de MB desde las otras pestañas trababa la página en el celular.
const lenguajeVisible = () => !$('#tab-lenguaje').hidden;
async function prefetch() {
  const idle = () => new Promise(r => (window.requestIdleCallback || setTimeout)(r, { timeout: 2000 }));
  const checked = m => $(`input[value="${m.id}"]`)?.checked ? 0 : 1;
  const age = new Map(metas.map((m, i) => [m.id, i]));
  const plan = prefetchPlan();
  const queue = [...metas].filter(m => plan.all || !checked(m))
    .sort((a, b) => checked(a) - checked(b) || age.get(b.id) - age.get(a.id));
  const worker = async () => {
    for (let meta; (meta = queue.shift());) {
      while (running || !lenguajeVisible()) await new Promise(r => setTimeout(r, 500));
      await idle();
      try {
        const entry = await load(meta);
        if (!entry.warm) { await candidates(entry, [0], 1); entry.warm = true; }   // compila los shaders de WebGL una vez
      } catch (e) { console.warn('precarga', meta.id, e); setLoadState(meta, 'error al precargar'); }
    }
  };
  await Promise.all(Array.from({ length: plan.workers }, worker));
}

// Caché persistente de los archivos del modelo (Cache Storage), direccionada por contenido:
// - models.json trae el SHA-256 de cada archivo (lo calcula export_models.py); cada archivo se guarda con su hash
//   en la clave (`…/archivo?h=<sha>`);
// - si ya está guardado con ese hash, se usa sin preguntar nada a la red: un modelo se baja UNA vez por
//   dispositivo, aunque haya deploys nuevos o el servidor cambie fechas o ETags;
// - solo si el contenido cambió de verdad (otro hash: modelo reexportado distinto) se baja ese archivo, y se
//   borran las copias viejas del mismo archivo.
// Sin hashes en models.json (export antiguo) cae a la red normal.
const MODEL_CACHE = 'models-v2';
async function openCache() { try { return await caches.open(MODEL_CACHE); } catch { return null; } }   // sin Cache Storage (p. ej. http)
Promise.resolve(window.caches?.delete('models-v1')).catch(() => {});   // caché anterior (por ETag): ya no se usa
// Que el navegador no borre los modelos al faltar espacio (en iPhone, sin esto Safari borra todo tras 7 días sin
// visitas). Se pide recién al guardar el primer archivo: Firefox lo pregunta con un aviso, y no tiene sentido
// pedirlo a quien solo mira la página sin bajar modelos.
let persistAsked = null;
function requestPersist() {
  persistAsked ??= Promise.resolve(navigator.storage?.persist?.()).catch(() => false).then(showCacheStatus);
}

// SHA-256 en hex, o null si no hay crypto.subtle (página servida por http): entonces no se verifica
async function sha256(buf) {
  if (!crypto?.subtle) return null;
  const h = new Uint8Array(await crypto.subtle.digest('SHA-256', buf));
  return Array.from(h, b => b.toString(16).padStart(2, '0')).join('');
}

// Línea de estado del caché: cuánto ocupa, cuánto permite el navegador y si es persistente (para diagnosticar en celular)
async function showCacheStatus() {
  const el = $('#cache-status');
  if (!el) return;
  if (!window.caches) { el.textContent = 'caché de modelos: no disponible en este navegador (se descargan en cada visita)'; return; }
  const est = await navigator.storage?.estimate?.().catch(() => null);
  const mb = b => `${Math.round(b / 1e6).toLocaleString()} MB`;
  const p = await Promise.resolve(navigator.storage?.persisted?.()).catch(() => false);
  el.textContent = 'caché de modelos: ' + (est ? `${mb(est.usage)} usados de ${mb(est.quota)} disponibles` : 'activa') +
    ` · persistente: ${p ? 'sí' : 'no (el navegador puede borrarla)'}`;
}

function modelFetcher(meta) {
  const hashes = meta.files || {};
  const stats = { cached: 0, network: 0, saveError: null };
  const fetchFunc = async (url, init) => {
    const href = new URL(url, location.href);
    const name = href.pathname.split('/').pop();
    const sha = hashes[name];
    const cache = sha && await openCache();
    if (!cache) { stats.network++; return fetch(url, init); }
    const key = `${href.origin}${href.pathname}?h=${sha}`;
    const hit = await cache.match(key);
    if (hit) { stats.cached++; requestPersist(); return hit; }
    stats.network++;
    const net = await fetch(key, { ...init, cache: 'no-store' });   // ?h= evita cualquier caché HTTP intermedia vieja
    if (!net.ok) return net;
    // se verifica el contenido antes de guardarlo: una descarga cortada o un archivo de otro deploy (models.json
    // viejo) quedaría guardado para siempre con un hash que no es el suyo
    const buf = await net.arrayBuffer();
    const res = new Response(buf, { status: net.status, statusText: net.statusText, headers: net.headers });
    const got = await sha256(buf);
    if (got && got !== sha) {
      stats.saveError = 'el archivo no coincide con su hash';
      console.warn('hash distinto: no se guarda en caché', key, got);
      return res;
    }
    for (const req of await cache.keys()) {   // copias de otra versión del mismo archivo
      const u = new URL(req.url);
      if (u.pathname === href.pathname && u.search !== `?h=${sha}`) await cache.delete(req);
    }
    try { await cache.put(key, res.clone()); requestPersist(); }
    catch (e) {   // sin espacio (QuotaExceededError) u otro: antes se ignoraba y el modelo se bajaba en cada visita
      stats.saveError = e?.name === 'QuotaExceededError' ? 'sin espacio' : (e?.name || 'error');
      console.warn('no se pudo guardar en caché', key, e);
    }
    return res;
  };
  // ¿están todos los archivos del modelo ya guardados? (para decir "desde caché" o "descargando")
  const allCached = async () => {
    const cache = Object.keys(hashes).length && await openCache();
    if (!cache) return false;
    const base = new URL(`models/${meta.id}/`, location.href).href;
    const hits = await Promise.all(Object.entries(hashes).map(([n, h]) => cache.match(`${base}${n}?h=${h}`)));
    return hits.every(Boolean);
  };
  return { fetchFunc, stats, allCached };
}

async function loadModel(meta) {
  const base = `models/${meta.id}/`;
  const { fetchFunc: cachedFetch, stats, allCached } = modelFetcher(meta);
  const fromCache = await allCached().catch(() => false);
  const verb = fromCache ? 'cargando desde caché' : 'descargando';
  setLoadState(meta, verb + '…');
  const model = await tf.loadGraphModel(base + 'model.json', {
    fetchFunc: cachedFetch,
    onProgress: f => setLoadState(meta, `${verb}… ${Math.round(100 * f)}%`),
  });
  let encode, decode;
  if (meta.tokens === 'bpe') {
    const bpe = new ByteLevelBPE(await (await cachedFetch(base + 'tokenizer.json')).json());
    encode = t => bpe.encode(t);
    decode = ids => bpe.decode(ids);
  } else {
    const words = await (await cachedFetch(base + 'vocab.json')).json();
    const index = new Map(words.map((w, i) => [w, i]).filter(([w]) => w));
    encode = text => {
      const ids = [];
      for (const raw of text.toLowerCase().split(/\s+/).filter(Boolean)) {
        const id = index.get(stripWord(raw));
        if (id !== undefined && id !== meta.unk) ids.push(id);
        else if (meta.unk !== null && /[\p{L}\p{N}]/u.test(raw)) ids.push(meta.unk);
      }
      return ids;
    };
    decode = ids => ids.map(i => words[i] ?? '<unk>').join(' ');
  }
  setLoadState(meta, stats.saveError ? `listo, pero no se pudo guardar en caché (${stats.saveError}): se volverá a descargar`
    : stats.network === 0 ? 'listo (del caché)' : stats.cached === 0 ? 'listo (descargado y guardado)' : 'listo (completado y guardado)');
  showCacheStatus();
  return { meta, model, encode, decode };
}

// Los k tokens más probables: top-k en la GPU, así solo se transfieren k valores (no los 8.192 logits) y sin
// bloquear la página (data() asíncrono en vez de dataSync(), como recomienda la guía de TF.js).
async function candidates(entry, ids, k) {
  const [values, indices] = tf.tidy(() => {
    const logits = logitsFor(entry, ids).reshape([-1]).toFloat();   // float32: el top-k de fp16 en algunos celulares falla
    const t = tf.topk(logits, Math.min(k, logits.size));
    return [t.values, t.indices];
  });
  try { return { values: await values.data(), indices: await indices.data() }; }
  finally { values.dispose(); indices.dispose(); }
}

function logitsFor(entry, ids) {
  const { meta, model } = entry;
  const W = meta.window;
  let ctx = ids.slice(-W);
  if (ctx.length === 0) ctx = [0];
  let n = ctx.length;
  // Andes: relleno a la izquierda (como se entrenó). Los demás: a la derecha + posición n.
  if (meta.fixed_window) { ctx = Array(W - n).fill(0).concat(ctx); n = W; }
  else ctx = ctx.concat(Array(W - n).fill(0));
  return tf.tidy(() => model.execute({ ids: tf.tensor2d([ctx], [1, W], 'int32'), n: tf.scalar(n, 'int32') }));   // tensor (llamar dentro de tf.tidy)
}

// values/indices vienen del top-k, ya ordenados de mayor a menor
function sample({ values, indices }, temperature, topK, banned) {
  const top = [];
  for (let j = 0; j < indices.length && top.length < topK; j++) if (!banned.has(indices[j])) top.push(j);
  const max = values[top[0]] / temperature;
  const p = top.map(j => Math.exp(values[j] / temperature - max));
  let r = Math.random() * p.reduce((a, b) => a + b, 0);
  for (let j = 0; j < top.length; j++) { r -= p[j]; if (r <= 0) return indices[top[j]]; }
  return indices[top[top.length - 1]];
}

async function generate(entry, prompt, out, opts) {
  const { meta } = entry;
  const ids = entry.encode(prompt);
  const start = ids.length;
  const banned = new Set(meta.unk !== null ? [meta.unk] : []);
  const n = meta.tokens === 'bpe' ? opts.n * 1.5 : opts.n;   // ~1.5 tokens BPE por palabra
  out.textContent = '';
  for (let i = 0; i < n && running; i++) {
    const cand = await candidates(entry, ids, opts.topK + banned.size);
    if (cand.values.some(v => !Number.isFinite(v))) {   // NaN/inf (p. ej. GPU del celular en 16 bits): detener en vez de muestrear basura
      out.textContent += ' [NaN: generación detenida]';
      break;
    }
    ids.push(sample(cand, opts.temperature, opts.topK, banned));
    out.textContent = entry.decode(ids.slice(start));
    await tf.nextFrame();
  }
}

function card(meta) {
  const el = document.createElement('article');
  el.className = 'card';
  el.innerHTML = `
    <header>
      <label><input type="checkbox" value="${meta.id}" checked> <b>${meta.title}</b></label>
      <span class="tag">${meta.role}</span>
    </header>
    <p class="meta">${(meta.params / 1e6).toFixed(1)}M parámetros · ${meta.tokens === 'bpe' ? 'BPE 8192' : 'palabras'} · contexto ${meta.window} · <span id="state-${meta.id}">en cola</span></p>
    <p class="out" id="out-${meta.id}"></p>`;
  return el;
}

async function run() {
  if (running) { running = false; return; }
  running = true;
  $('#go').textContent = 'Detener';
  const opts = { n: +$('#n').value, temperature: +$('#temp').value, topK: +$('#topk').value };
  const prompt = $('#prompt').value;
  const chosen = metas.filter(m => $(`input[value="${m.id}"]`).checked);
  try {
    for (const meta of chosen) {
      const out = $(`#out-${meta.id}`);
      out.textContent = 'cargando modelo…';   // si ya estaba precargado, se reemplaza al instante
      const entry = await load(meta);
      await generate(entry, prompt, out, opts);
      if (!running) break;
    }
  } catch (e) {
    console.error(e);
    $('#status').textContent = 'Error: ' + e.message;
  }
  running = false;
  $('#go').textContent = 'Generar';
}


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
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');
let tipEl;
function tip(el, html) {
  el.addEventListener('pointerenter', () => { tipEl ??= document.body.appendChild(Object.assign(document.createElement('div'), { className: 'tip' })); tipEl.innerHTML = html; tipEl.hidden = false; });
  el.addEventListener('pointermove', e => { tipEl.style.left = e.clientX + 12 + 'px'; tipEl.style.top = e.clientY - 34 + 'px'; });
  el.addEventListener('pointerleave', () => { tipEl.hidden = true; });
}
const niceMax = (v, step) => Math.ceil(v / step) * step;
// MoE (Schiphol v2): los gráficos usan los parámetros ACTIVOS (los que usa cada token = cómputo); los totales van como
// punto fantasma, para ver dónde se separan las dos curvas
const activeOf = m => m.active_params ?? m.params;
const paramsText = m => m.active_params ? `${(m.active_params / 1e6).toFixed(1)}M activos · ${(m.params / 1e6).toFixed(1)}M totales` : `${(m.params / 1e6).toFixed(1)}M params`;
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

function familyChart(box, models) {
  // Inteligencia por familia: BLiMP en vocab (el único examen que corren todos) según la versión.
  const W = 640, H = 420, L = 44, R = 150, T = 12, B = 44;
  const pts = models.filter(m => m.blimp_covered != null && familyOf(m));
  const ys = pts.flatMap(m => [100 * m.blimp_covered - ci95(m.blimp_covered), 100 * m.blimp_covered + ci95(m.blimp_covered)]);
  const y0 = Math.floor(Math.min(...ys) / 5) * 5, y1 = niceMax(Math.max(...ys), 5);
  // Eje X: parámetros en escala log (lo habitual en scaling laws: Kaplan, Chinchilla)
  const lxs = pts.flatMap(m => [Math.log10(activeOf(m)), Math.log10(m.params)]);   // el rango incluye los totales (fantasmas)
  const x0 = Math.floor(Math.min(...lxs) * 2) / 2, x1 = Math.ceil(Math.max(...lxs) * 2) / 2;
  const Xp = p => L + (Math.log10(p) - x0) / (x1 - x0) * (W - L - R), Y = v => T + (y1 - v) / (y1 - y0) * (H - T - B);
  const X = m => Xp(activeOf(m));
  const fmtP = p => p >= 1e6 ? `${p / 1e6}M` : `${p / 1e3}K`;
  let g = '';
  for (let v = y0; v <= y1; v += 5) g += `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${v}%</text>`;
  for (let e = Math.ceil(x0); e <= x1; e++) for (const k of [1, 3]) {
    const p = k * 10 ** e, xv = L + (Math.log10(p) - x0) / (x1 - x0) * (W - L - R);
    if (Math.log10(p) >= x0 && Math.log10(p) <= x1) g += `<text x="${xv}" y="${H - 12}" text-anchor="middle">${fmtP(p)}</text>`;
  }
  g += `<text x="${(W - R + L) / 2}" y="${H}" text-anchor="middle">parámetros (escala log)</text>`;
  box.innerHTML = `<h3>Inteligencia por familia</h3><p class="note">BLiMP en vocab (% de pares gramaticales bien elegidos; azar = 50%) según el tamaño del modelo (parámetros activos; en MoE el punto fantasma son los totales); cada línea une las versiones de una familia en orden. Es el único examen que todos los modelos pueden hacer. ${ciToggle()}</p>`;
  const svg = document.createElementNS(SVGNS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', 'BLiMP en vocab por versión de cada familia');
  svg.innerHTML = g;
  // etiquetas finales sin choques: ordenar por y y separar al menos 14px
  const labY = {};
  const ends = FAMILIES.map(([k]) => pts.filter(m => familyOf(m)[0] === k).sort((a, b) => versionOf(a) - versionOf(b)).at(-1))
    .filter(Boolean).map(m => [familyOf(m)[0], Y(100 * m.blimp_covered) + 4]).sort((a, b) => a[1] - b[1]);
  ends.forEach(([k, y], i) => { labY[k] = i ? Math.max(y, labY[ends[i - 1][0]] + 14) : y; });
  for (const [key, cls] of FAMILIES) {
    const name = key;
    const fam = pts.filter(m => familyOf(m)[0] === key).sort((a, b) => versionOf(a) - versionOf(b));
    if (!fam.length) continue;
    const grp = document.createElementNS(SVGNS, 'g'); grp.setAttribute('class', cls);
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
        const gh = document.createElementNS(SVGNS, 'circle');
        Object.entries({ cx: Xp(m.params), cy: y, r: 14, fill: 'transparent' }).forEach(([a, b]) => gh.setAttribute(a, b));
        tip(gh, `<b>${esc(m.title)}</b> (parámetros totales)<br>${paramsText(m)}`); grp.appendChild(gh);
      }
      const c = document.createElementNS(SVGNS, 'path');
      c.setAttribute('d', 'M0,0' + SHAPES[FAMILIES.findIndex(([k]) => k === key)]);
      // versión más antigua chica y clarita → última grande y saturada, para leer la trayectoria de la familia
      const t = fam.length > 1 ? i / (fam.length - 1) : 1;
      c.setAttribute('transform', `translate(${X(m)},${Y(100 * m.blimp_covered)}) scale(${MARK_SCALE * (0.5 + 0.7 * t)})`);
      c.setAttribute('fill', 'var(--c)'); c.setAttribute('fill-opacity', fam.length > 1 ? 0.3 + 0.7 * i / (fam.length - 1) : 1);
      c.setAttribute('stroke', 'var(--c)'); c.setAttribute('stroke-width', 1); c.setAttribute('vector-effect', 'non-scaling-stroke');
      grp.appendChild(c);
      const hit = document.createElementNS(SVGNS, 'circle');
      hit.setAttribute('cx', X(m)); hit.setAttribute('cy', Y(100 * m.blimp_covered)); hit.setAttribute('r', 14); hit.setAttribute('fill', 'transparent');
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
  const svg = document.createElementNS(SVGNS, 'svg'); svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', title);
  svg.innerHTML = s;
  ms.forEach((m, i) => {
    const v = m[key], h = Math.max(2, (v - lo) / (hi - lo || 1) * (H - T - B));
    const x = L + i * bw + gap / 2, w = bw - gap, y = H - B - h;
    const grp = document.createElementNS(SVGNS, 'g'); grp.setAttribute('class', familyOf(m)[2]);
    const r = Math.min(4, w / 2);
    grp.innerHTML = `<path d="M${x},${H - B}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${H - B}Z" fill="var(--c)" opacity="${v === best ? 1 : 0.55}"/>` +
      (v === best || ms.length <= 6 ? `<text class="val" x="${x + w / 2}" y="${y - 5}" text-anchor="middle">${fmt(v)}</text>` : '') +
      `<text x="${x + w / 2}" y="${H - B + 14}" text-anchor="middle">${esc(familyOf(m)[1].slice(0, 3))}</text>` +
      `<text x="${x + w / 2}" y="${H - B + 27}" text-anchor="middle">v${versionOf(m)}</text>`;
    const hit = document.createElementNS(SVGNS, 'rect');
    Object.entries({ x: x, y: T, width: w, height: H - T - B, fill: 'transparent' }).forEach(([a, b]) => hit.setAttribute(a, b));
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
  const xs = best.flatMap(m => [Math.log10(activeOf(m)), Math.log10(m.params)]);
  const ys = best.flatMap(m => [100 * m.blimp_covered - ci95(m.blimp_covered), 100 * m.blimp_covered + ci95(m.blimp_covered)]);
  const W = 640, H = 420, L = 44, R = 90, T = 14, B = 44;
  const allX = xs, allY = ys;
  const x0 = Math.floor(Math.min(...allX) * 2) / 2, x1 = Math.ceil(Math.max(...allX) * 2) / 2;
  const y0 = Math.floor(Math.min(...allY) / 5) * 5, y1 = niceMax(Math.max(...allY), 5);
  const X = p => L + (Math.log10(p) - x0) / (x1 - x0) * (W - L - R), Y = v => T + (y1 - v) / (y1 - y0) * (H - T - B);
  const fmtP = p => p >= 1e6 ? `${p / 1e6}M` : `${p / 1e3}K`;
  let g = '';
  for (let v = y0; v <= y1; v += 5) g += `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${v}%</text>`;
  for (let e = Math.ceil(x0); e <= x1; e++) for (const k of [1, 3]) {
    const p = k * 10 ** e;
    if (Math.log10(p) >= x0 && Math.log10(p) <= x1) g += `<text x="${X(p)}" y="${H - 12}" text-anchor="middle">${fmtP(p)}</text>`;
  }
  g += `<text x="${(W - R + L) / 2}" y="${H}" text-anchor="middle">parámetros (escala log)</text>`;
  // camino entre los mejores de cada familia por parámetros activos, y uno fantasma por los totales (se separan con MoE)
  const pathOf = pts => pts.map((p, i) => (i ? 'L' : 'M') + p).join('');
  if (best.some(m => m.active_params))
    g += `<path d="${pathOf(best.map(m => [X(m.params), Y(100 * m.blimp_covered)]))}" fill="none" stroke="var(--mute)" stroke-width="1.5" stroke-dasharray="4 4" opacity=".35"/>`;
  g += `<path d="${pathOf(best.map(m => [X(activeOf(m)), Y(100 * m.blimp_covered)]))}" fill="none" stroke="var(--mute)" stroke-width="1.5" opacity=".5"/>`;
  box.innerHTML = `<h3>Camino de los modelos</h3><p class="note">BLiMP en vocab del mejor modelo de cada familia según sus parámetros activos (los que usa cada token). Con MoE, el punto fantasma y la línea punteada son los parámetros totales. ${ciToggle()}</p>`;
  const svg = document.createElementNS(SVGNS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', 'Mejor modelo de cada familia según su tamaño');
  svg.innerHTML = g;
  const add = (cls, shape, x, y, filled, label, html, [dx, dy, anchor] = [11, 4, 'start']) => {
    const grp = document.createElementNS(SVGNS, 'g'); if (cls) grp.setAttribute('class', cls);
    grp.innerHTML = `<path d="M0,0${shape}" transform="translate(${x},${y}) scale(${MARK_SCALE})" vector-effect="non-scaling-stroke" fill="${filled ? 'var(--c)' : 'var(--card)'}" stroke="${filled ? 'var(--card)' : (cls ? 'var(--c)' : 'var(--fg)')}" stroke-width="${filled ? 1.5 : 2}"/>` +
      `<text class="val" x="${x + dx}" y="${y + dy}" text-anchor="${anchor}">${esc(label)}</text>`;
    const hit = document.createElementNS(SVGNS, 'circle');
    Object.entries({ cx: x, cy: y, r: 14, fill: 'transparent' }).forEach(([a, b]) => hit.setAttribute(a, b));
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
      const y = Y(100 * m.blimp_covered), grp = document.createElementNS(SVGNS, 'g'); grp.setAttribute('class', FAMILIES[fi][1]);
      grp.innerHTML = ghostLink(X(m.active_params), X(m.params), y) + ghostMark(SHAPES[fi], X(m.params), y);
      const gh = document.createElementNS(SVGNS, 'circle');
      Object.entries({ cx: X(m.params), cy: y, r: 14, fill: 'transparent' }).forEach(([a, b]) => gh.setAttribute(a, b));
      tip(gh, `<b>${esc(m.title)}</b> (parámetros totales)<br>${paramsText(m)}`); grp.appendChild(gh); svg.appendChild(grp);
    }
    const e = ci95(m.blimp_covered), v = 100 * m.blimp_covered;
    if (e) { const wg = document.createElementNS(SVGNS, 'g'); wg.setAttribute('class', FAMILIES[fi][1]); wg.innerHTML = whisker(X(activeOf(m)), Y(v - e), Y(v + e)); svg.appendChild(wg); }
    add(FAMILIES[fi][1], SHAPES[fi], X(activeOf(m)), Y(100 * m.blimp_covered), true, m.family,
      `<b>${esc(m.title)}</b><br>BLiMP en vocab ${blimpText(m)} · ${paramsText(m)}`, LABEL_POS[m.family]);
  });
  fitHits(svg);
  box.appendChild(svg);
  $('#roadmap-table').innerHTML = '<thead><tr><th>Familia</th><th>Modelo</th><th>Params</th><th>BLiMP en vocab</th></tr></thead><tbody>' +
    best.map(m => `<tr><td>${esc(m.family)}</td><td>${esc(m.title)}</td><td>${m.active_params ? `${(m.active_params / 1e6).toFixed(1)}M activos (${(m.params / 1e6).toFixed(1)}M totales)` : `${(m.params / 1e6).toFixed(1)}M`}</td><td>${(100 * m.blimp_covered).toFixed(1)}%</td></tr>`).join('') + '</tbody>';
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
  const fmtP = p => p >= 1e6 ? `${p / 1e6}M` : `${p / 1e3}K`;
  let g = '';
  for (let v = y0; v <= y1 + 1e-9; v += 0.025) g += `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(3)}</text>`;
  for (let e = Math.ceil(x0); e <= x1; e++) for (const k of [1, 2, 5]) {
    const p = k * 10 ** e;
    if (Math.log10(p) >= x0 && Math.log10(p) <= x1) g += `<text x="${Xp(p)}" y="${H - 12}" text-anchor="middle">${fmtP(p)}</text>`;
  }
  g += `<text x="${(W - R + L) / 2}" y="${H}" text-anchor="middle">parámetros activos (escala log)</text>`;
  box.innerHTML = `<h3>Compresión: la métrica más fiel (desde Florianópolis)</h3><p class="note">Bytes por bit (= 1 / bits por byte: cuánto texto cabe en cada bit de predicción; mayor es mejor) en texto que ningún modelo vio: WikiText test y FineWeb-Edu held-out con igual peso, para no favorecer a la familia que entrenó con uno de los dos. Predecir bien es comprimir, y la compresión sigue casi en línea recta a la inteligencia medida en otros exámenes (Huang et al. 2024). Con millones de bytes, su error es mínimo. Solo modelos BPE: los de palabras no pueden puntuar todo el texto. Eje x: parámetros activos; con MoE, el punto fantasma son los totales.</p>`;
  const svg = document.createElementNS(SVGNS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', 'Bytes por bit por versión de cada familia BPE');
  svg.innerHTML = g;
  for (const [key, cls] of FAMILIES) {
    const fam = pts.filter(m => m.family === key).sort((a, b) => versionOf(a) - versionOf(b));
    if (!fam.length) continue;
    const fi = FAMILIES.findIndex(([k]) => k === key), grp = document.createElementNS(SVGNS, 'g'); grp.setAttribute('class', cls);
    let inner = `<path d="${fam.map((m, i) => `${i ? 'L' : 'M'}${X(m)},${Y(val(m))}`).join('')}" fill="none" stroke="var(--c)" stroke-width="${2 * Z}" stroke-linejoin="round"/>`;
    const last = fam.at(-1);
    inner += `<text class="val" x="${Xp(last.params) + 14}" y="${Y(val(last)) + 4}">${esc(key)} ${val(last).toFixed(3)}</text>`;
    grp.innerHTML = inner;
    fam.forEach((m, i) => {
      const t = fam.length > 1 ? i / (fam.length - 1) : 1, y = Y(val(m));
      if (m.active_params) {   // fantasma en los parámetros totales, con su tooltip como en los otros gráficos
        grp.insertAdjacentHTML('beforeend', ghostLink(X(m), Xp(m.params), y) + ghostMark(SHAPES[fi], Xp(m.params), y));
        const gh = document.createElementNS(SVGNS, 'circle');
        Object.entries({ cx: Xp(m.params), cy: y, r: 14, fill: 'transparent' }).forEach(([a, b]) => gh.setAttribute(a, b));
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
      const hit = document.createElementNS(SVGNS, 'circle');
      Object.entries({ cx: X(m), cy: y, r: 14, fill: 'transparent' }).forEach(([a, b]) => hit.setAttribute(a, b));
      tip(hit, `<b>${esc(m.title)}</b><br>${val(m).toFixed(3)} bytes/bit (WikiText ${(1 / m.test_bpb).toFixed(3)} · FineWeb ${(1 / m.fineweb_bpb).toFixed(3)})<br>${paramsText(m)}`);
      grp.appendChild(hit);
    });
    svg.appendChild(grp);
  }
  fitHits(svg);
  box.appendChild(svg);
}

function benchCharts(data) {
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

// versiones sin pesos evaluables todavía: salen en la tabla con el motivo
const PENDING = [
  ['Andes v1', 'no aprende: post-norm con 6 capas y LR 1e-3 sin warmup se queda prediciendo la palabra más común (val acc 0.09; Xiong et al. 2020). Andes v2 lo corrigió con pre-norm y 4 capas; no se reentrena', 'Andes v2'],];

// lo que agregó cada modelo respecto del anterior: [técnica, paper, url] (sin paper = cambio propio de datos/escala)
const A = (t, a) => `<a href="${a}">${t}</a>`;
const IMPROVEMENTS = {
  w2v_17: ['Embeddings Word2Vec + Dense', A('Mikolov et al. 2013', 'https://arxiv.org/abs/1301.3781')],
  rnn_18: ['RNN manual', A('Elman 1990', 'https://doi.org/10.1207/s15516709cog1402_1')],
  rnn_19: ['BPTT truncado + gradient clipping', A('Pascanu et al. 2013', 'https://arxiv.org/abs/1211.5063')],
  rnn_attn_20: ['Atención aditiva sobre la RNN', A('Bahdanau et al. 2015', 'https://arxiv.org/abs/1409.0473')],
  sa_21: ['Self-attention (sin RNN)', A('Vaswani et al. 2017', 'https://arxiv.org/abs/1706.03762')],
  sa_21_v2: ['Ventana de 32 palabras', 'propio'],
  sa_21_v3: ['Embeddings entrenables', 'propio'],
  mini_22: ['Bloques apilados + FFN + máscara causal', A('Vaswani et al. 2017', 'https://arxiv.org/abs/1706.03762')],
  mini_22_v2: ['Word2Vec entrenable', 'propio'],
  mini_23: ['Warmup lineal del LR', A('Vaswani et al. 2017 §5.3', 'https://arxiv.org/abs/1706.03762')],
  mini_23_v2: ['Vocabulario 9.2K (Word2Vec v4)', 'propio'],
  mini_23_v3: ['Teacher forcing en todas las posiciones', A('Williams &amp; Zipser 1989', 'https://doi.org/10.1162/neco.1989.1.2.270')],
  andes_v2: ['Pre-norm', A('Xiong et al. 2020', 'https://arxiv.org/abs/2002.04745')],
  andes_v3: ['4× datos (20M chars)', 'propio'],
  andes_v4: ['float32 en vez de fp16 (NaN)', A('Micikevicius et al. 2018', 'https://arxiv.org/abs/1710.03740')],
  ezeiza_v1: ['Más ancho que profundo (9M)', A('The Depth Delusion, 2026', 'https://arxiv.org/abs/2601.20994')],
  ezeiza_v2: ['Split sin fuga + &lt;unk&gt;', 'propio'],
  ezeiza_v3: ['Weight tying + coseno', A('Press &amp; Wolf 2017', 'https://arxiv.org/abs/1608.05859') + ' · ' + A('Loshchilov &amp; Hutter 2017', 'https://arxiv.org/abs/1608.03983')],
  ezeiza_v4: ['4× datos y contexto 256', 'propio'],
  florianopolis: ['Tokenizador BPE a nivel de bytes', A('Sennrich et al. 2016', 'https://arxiv.org/abs/1508.07909') + ' · ' + A('Radford et al. 2019 (GPT-2)', 'https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf')],
  florianopolis_v2: ['Más params contra el underfitting', 'propio'],
  florianopolis_v3: ['Texto limpio, más datos únicos', 'propio'],
  florianopolis_v4: ['Sin cuello de 128 dims, sin dropout, AdamW', A('Yang et al. 2018', 'https://arxiv.org/abs/1711.03953') + ' · ' + A('Godey et al. 2024', 'https://arxiv.org/abs/2404.07647') + ' · Liu, Bauer &amp; Manning 2025 · ' + A('Loshchilov &amp; Hutter 2019', 'https://arxiv.org/abs/1711.05101')],
  florianopolis_v5: ['Tamaño Chinchilla, ~4 epochs, LR de Kaplan, bf16', A('Hoffmann et al. 2022', 'https://arxiv.org/abs/2203.15556') + ' · ' + A('Muennighoff et al. 2023', 'https://arxiv.org/abs/2305.16264') + ' · ' + A('Kaplan et al. 2020', 'https://arxiv.org/abs/2001.08361') + ' · ' + A('Kalamkar et al. 2019', 'https://arxiv.org/abs/1905.12322')],
  biscay: ['Datos educativos (FineWeb-Edu)', A('Penedo et al. 2024', 'https://arxiv.org/abs/2406.17557')],
  biscay_v2: ['Annealing con WikiText al final', A('Blakeney et al. 2024', 'https://arxiv.org/abs/2406.03476')],
  biscay_v3: ['RoPE + RMSNorm + SwiGLU', A('Su et al. 2021', 'https://arxiv.org/abs/2104.09864') + ' · ' + A('Zhang &amp; Sennrich 2019', 'https://arxiv.org/abs/1910.07467') + ' · ' + A('Shazeer 2020', 'https://arxiv.org/abs/2002.05202')],
  schiphol_v2: ['Mixture of Experts (top-1)', A('Fedus et al. 2021 (Switch)', 'https://arxiv.org/abs/2101.03961')],
};

async function benchmarks() {
  let data;
  try { data = await (await fetch('benchmarks.json', { cache: 'no-cache' })).json(); } catch { return; }
  // todo ranking en "mayor es mejor": bytes por bit = 1 / bits por byte
  for (const m of data.models) {
    m.test_bytes_per_bit = m.test_bpb == null ? null : 1 / m.test_bpb;
    m.fineweb_bytes_per_bit = m.fineweb_bpb == null ? null : 1 / m.fineweb_bpb;
    // sentido común normalizado por el azar de cada examen: (acc − azar) / (1 − azar), 0 = azar, 1 = perfecto.
    // propio: sin esto, 50% en un examen de 4 opciones (muy bueno) y 50% en uno de 2 (azar) promediaban igual
    const CHANCE = { hellaswag: 0.25, piqa: 0.5, arc_easy: 0.25, sciq: 0.25 };  // n.º de opciones de cada examen
    const parts = Object.entries(CHANCE).filter(([k]) => m[k] != null).map(([k, c]) => (m[k] - c) / (1 - c));
    m.commonsense = parts.length === 4 ? parts.reduce((a, b) => a + b) / 4 : null;
  }
  const pct = v => v == null ? null : (100 * v).toFixed(1) + '%';
  const cols = [
    ['Modelo', m => m.title],
    ['Mejora', m => IMPROVEMENTS[m.id]?.[0]],
    ['Paper', m => IMPROVEMENTS[m.id]?.[1]],
    ['Params', m => (m.params / 1e6).toFixed(1) + 'M' + (m.active_params ? ` (${(m.active_params / 1e6).toFixed(1)}M activos)` : '')],
    ['Train', m => m.train_chars == null ? '0.19M chars' : Math.round(m.train_chars / 1e6) + 'M chars'],
    ['Datos', m => m.train_chars == null ? 'gaianet/london' : ['Biscay', 'Schiphol'].includes(m.family) ? 'WikiText-103 + FineWeb-Edu' : 'WikiText-103'],
    ['Test bytes/bit', m => m.test_bytes_per_bit?.toFixed(3), 'max'],
    ['FineWeb bytes/bit', m => m.fineweb_bytes_per_bit?.toFixed(3), 'max'],
    ['Test ppl/palabra', m => m.test_word_ppl == null ? null : `${m.test_word_ppl.toFixed(1)} (${pct(m.test_coverage)} cob.)`],
    ['BLiMP en vocab', m => pct(m.blimp_covered), 'max'],
    ['BLiMP todo', m => pct(m.blimp), 'max'],
    ['LAMBADA', m => pct(m.lambada_acc), 'max'],
    ['HellaSwag', m => pct(m.hellaswag), 'max'],
    ['PIQA', m => pct(m.piqa), 'max'],
    ['ARC-Easy', m => pct(m.arc_easy), 'max'],
    ['SciQ', m => pct(m.sciq), 'max'],
    ['Sentido común', m => pct(m.commonsense), 'max'],
  ];
  const raw = { 'Test bytes/bit': 'test_bytes_per_bit', 'FineWeb bytes/bit': 'fineweb_bytes_per_bit', 'BLiMP en vocab': 'blimp_covered', 'BLiMP todo': 'blimp', 'LAMBADA': 'lambada_acc',
    'HellaSwag': 'hellaswag', 'PIQA': 'piqa', 'ARC-Easy': 'arc_easy', 'SciQ': 'sciq', 'Sentido común': 'commonsense' };
  // columnas clave (tabla resumida): exámenes externos, que no favorecen al dataset de entrenamiento
  // (bytes/bit en WikiText/FineWeb premia a quien entrenó con esa distribución); el resto solo con la tabla expandida
  const KEY_COLS = new Set(['Modelo', 'Params', 'Train', 'BLiMP en vocab', 'LAMBADA', 'Sentido común']);
  const xc = name => KEY_COLS.has(name) ? '' : ' extra';
  const best = {};
  for (const [name, , dir] of cols) {
    if (!dir) continue;
    const vals = data.models.map(m => m[raw[name]]).filter(v => v != null);
    best[name] = dir === 'min' ? Math.min(...vals) : Math.max(...vals);
  }
  const table = $('#bench-table');
  const pending = PENDING.filter(([t]) => !data.models.some(m => m.title.startsWith(t)));
  const pendingRow = ([t, why]) => `<tr><td>${t}</td><td class="na" colspan="${cols.length - 1}" style="text-align:left">${why}</td></tr>`;
  table.innerHTML = '<thead><tr>' + cols.map(c => `<th class="${xc(c[0])}">${c[0]}</th>`).join('') + '</tr></thead><tbody>' +
    data.models.map(m => pending.filter(p => p[2] && m.title.startsWith(p[2])).map(pendingRow).join('') + '<tr>' + cols.map(([name, f]) => {
      const v = f(m);
      const cls = v == null ? 'na' : (raw[name] && m[raw[name]] === best[name] ? 'best' : '');
      return `<td class="${cls}${xc(name)}">${v ?? '—'}</td>`;
    }).join('') + '</tr>').join('') +
    // filas sin datos (PENDING): van justo antes del modelo `before` (orden de versiones), o al final
    pending.filter(p => !p[2] || !data.models.some(m => m.title.startsWith(p[2]))).map(pendingRow).join('') + '</tbody>';
  const d = data.datasets;
  $('#bench-meta').textContent = `WikiText-103 test: ${d.test.articles} artículos, ${(d.test.chars / 1e6).toFixed(2)}M chars · ` +
    `BLiMP: ${d.blimp.pairs.toLocaleString()} pares (${d.blimp.covered.toLocaleString()} en vocab) · ` +
    (d.fineweb ? `FineWeb-Edu held-out: ${(d.fineweb.chars / 1e6).toFixed(2)}M chars · ` : '') +
    `LAMBADA: ${d.lambada.passages.toLocaleString()} pasajes · ` +
    (d.hellaswag ? `HellaSwag ${d.hellaswag.items.toLocaleString()} · PIQA ${d.piqa.items.toLocaleString()} · ARC-Easy ${d.arc_easy.items.toLocaleString()} · SciQ ${d.sciq.items.toLocaleString()} ítems · ` : '') +
    `generado ${data.generated}`;
  $('#bench').hidden = false;
  benchCharts(data);
}

async function main() {
  benchmarks();
  tf.ready().then(() => { $('#status').textContent = `TF.js ${tf.version.tfjs} · backend ${tf.getBackend()}`; });
  showCacheStatus();
  metas = await (await fetch('models/models.json', { cache: 'no-cache' })).json();
  const grid = $('#models');
  metas.forEach(m => grid.appendChild(card(m)));
  $('#go').addEventListener('click', run);
  for (const id of ['temp', 'topk', 'n']) {
    const i = $('#' + id), v = $(`#${id}-v`);
    v.textContent = i.value;
    i.addEventListener('input', () => { v.textContent = i.value; });
  }
  document.querySelectorAll('#tab-lenguaje .chip').forEach(c => c.addEventListener('click', () => { $('#prompt').value = c.textContent; }));
  prefetch();
}

main();
