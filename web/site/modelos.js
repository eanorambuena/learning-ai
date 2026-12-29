// Cargar un modelo (pesos y tokenizador) y pedirle los tokens más probables.
import { ByteLevelBPE } from './bpe.js';
import { modelFetcher, showCacheStatus } from './cache-modelos.js';

const tf = window.tf;
const STRIP = new Set('.,;:!?()[]"\'-0123456789');
const loaded = new Map();   // id -> { meta, model, encode, decode }

function stripWord(w) {
  let a = 0, b = w.length;
  while (a < b && STRIP.has(w[a])) a++;
  while (b > a && STRIP.has(w[b - 1])) b--;
  return w.slice(a, b);
}

// Promesa por modelo: precarga en segundo plano y "Generar" comparten la misma descarga (nunca se baja dos veces).
export function load(meta) {
  if (!loaded.has(meta.id)) {
    const p = loadModel(meta).catch(e => { loaded.delete(meta.id); throw e; });
    loaded.set(meta.id, p);
  }
  return loaded.get(meta.id);
}

export function setLoadState(meta, text) {
  const el = document.getElementById(`state-${meta.id}`);
  if (el) el.textContent = text;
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
export async function candidates(entry, ids, k) {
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
export function sample({ values, indices }, temperature, topK, banned) {
  const top = [];
  for (let j = 0; j < indices.length && top.length < topK; j++) if (!banned.has(indices[j])) top.push(j);
  const max = values[top[0]] / temperature;
  const p = top.map(j => Math.exp(values[j] / temperature - max));
  let r = Math.random() * p.reduce((a, b) => a + b, 0);
  for (let j = 0; j < top.length; j++) { r -= p[j]; if (r <= 0) return indices[top[j]]; }
  return indices[top[top.length - 1]];
}
