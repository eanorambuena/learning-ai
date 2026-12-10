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

async function load(meta) {
  if (loaded.has(meta.id)) return loaded.get(meta.id);
  const base = `models/${meta.id}/`;
  const model = await tf.loadGraphModel(base + 'model.json');
  let encode, decode;
  if (meta.tokens === 'bpe') {
    const bpe = new ByteLevelBPE(await (await fetch(base + 'tokenizer.json')).json());
    encode = t => bpe.encode(t);
    decode = ids => bpe.decode(ids);
  } else {
    const words = await (await fetch(base + 'vocab.json')).json();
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
  const entry = { meta, model, encode, decode };
  loaded.set(meta.id, entry);
  return entry;
}

function logitsFor(entry, ids) {
  const { meta, model } = entry;
  const W = meta.window;
  let ctx = ids.slice(-W);
  if (ctx.length === 0) ctx = [0];
  let n = ctx.length;
  // Santiago: relleno a la izquierda (como se entrenó). Los demás: a la derecha + posición n.
  if (meta.fixed_window) { ctx = Array(W - n).fill(0).concat(ctx); n = W; }
  else ctx = ctx.concat(Array(W - n).fill(0));
  return tf.tidy(() => model.execute({ ids: tf.tensor2d([ctx], [1, W], 'int32'), n: tf.scalar(n, 'int32') }).dataSync());
}

function sample(logits, temperature, topK, banned) {
  const idx = Array.from(logits.keys()).filter(i => !banned.has(i));
  idx.sort((a, b) => logits[b] - logits[a]);
  const top = idx.slice(0, topK);
  const max = logits[top[0]] / temperature;
  const p = top.map(i => Math.exp(logits[i] / temperature - max));
  let r = Math.random() * p.reduce((a, b) => a + b, 0);
  for (let j = 0; j < top.length; j++) { r -= p[j]; if (r <= 0) return top[j]; }
  return top[top.length - 1];
}

async function generate(entry, prompt, out, opts) {
  const { meta } = entry;
  const ids = entry.encode(prompt);
  const start = ids.length;
  const banned = new Set(meta.unk !== null ? [meta.unk] : []);
  const n = meta.tokens === 'bpe' ? opts.n * 1.5 : opts.n;   // ~1.5 tokens BPE por palabra
  out.textContent = '';
  for (let i = 0; i < n && running; i++) {
    ids.push(sample(logitsFor(entry, ids), opts.temperature, opts.topK, banned));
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
    <p class="meta">${(meta.params / 1e6).toFixed(1)}M parámetros · ${meta.tokens === 'bpe' ? 'BPE 8192' : 'palabras'} · contexto ${meta.window}</p>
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
      out.textContent = 'cargando modelo…';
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

async function benchmarks() {
  let data;
  try { data = await (await fetch('benchmarks.json')).json(); } catch { return; }
  const pct = v => v == null ? null : (100 * v).toFixed(1) + '%';
  const cols = [
    ['Modelo', m => m.title],
    ['Params', m => (m.params / 1e6).toFixed(1) + 'M'],
    ['Train', m => Math.round(m.train_chars / 1e6) + 'M chars'],
    ['Test bits/byte', m => m.test_bpb?.toFixed(3), 'min'],
    ['Test ppl/palabra', m => m.test_word_ppl == null ? null : `${m.test_word_ppl.toFixed(1)} (${pct(m.test_coverage)} cob.)`],
    ['BLiMP en vocab', m => pct(m.blimp_covered), 'max'],
    ['BLiMP todo', m => pct(m.blimp), 'max'],
    ['LAMBADA', m => pct(m.lambada_acc), 'max'],
  ];
  const raw = { 'Test bits/byte': 'test_bpb', 'BLiMP en vocab': 'blimp_covered', 'BLiMP todo': 'blimp', 'LAMBADA': 'lambada_acc' };
  const best = {};
  for (const [name, , dir] of cols) {
    if (!dir) continue;
    const vals = data.models.map(m => m[raw[name]]).filter(v => v != null);
    best[name] = dir === 'min' ? Math.min(...vals) : Math.max(...vals);
  }
  const table = $('#bench-table');
  table.innerHTML = '<thead><tr>' + cols.map(c => `<th>${c[0]}</th>`).join('') + '</tr></thead><tbody>' +
    data.models.map(m => '<tr>' + cols.map(([name, f]) => {
      const v = f(m);
      const cls = v == null ? 'na' : (raw[name] && m[raw[name]] === best[name] ? 'best' : '');
      return `<td class="${cls}">${v ?? '—'}</td>`;
    }).join('') + '</tr>').join('') + '</tbody>';
  const d = data.datasets;
  $('#bench-meta').textContent = `WikiText-103 test: ${d.test.articles} artículos, ${(d.test.chars / 1e6).toFixed(2)}M chars · ` +
    `BLiMP: ${d.blimp.pairs.toLocaleString()} pares (${d.blimp.covered.toLocaleString()} en vocab) · ` +
    `LAMBADA: ${d.lambada.passages.toLocaleString()} pasajes · generado ${data.generated}`;
  $('#bench').hidden = false;
}

async function main() {
  benchmarks();
  $('#status').textContent = `TF.js ${tf.version.tfjs} · backend ${tf.getBackend()}`;
  metas = await (await fetch('models/models.json')).json();
  const grid = $('#models');
  metas.forEach(m => grid.appendChild(card(m)));
  $('#go').addEventListener('click', run);
  for (const id of ['temp', 'topk', 'n']) {
    const i = $('#' + id), v = $(`#${id}-v`);
    v.textContent = i.value;
    i.addEventListener('input', () => { v.textContent = i.value; });
  }
  document.querySelectorAll('.chip').forEach(c => c.addEventListener('click', () => { $('#prompt').value = c.textContent; }));
}

main();
