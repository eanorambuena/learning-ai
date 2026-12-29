// Pestaña Lenguaje: elegir modelos, precargarlos y generar texto.
import { benchmarks } from './benchmarks.js';
import { showCacheStatus } from './cache-modelos.js';
import { candidates, load, sample, setLoadState } from './modelos.js';
import { $ } from './util.js';

const tf = window.tf;
let metas = [];
let running = false;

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
