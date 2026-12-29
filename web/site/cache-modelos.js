import { $ } from './util.js';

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
export async function showCacheStatus() {
  const el = $('#cache-status');
  if (!el) return;
  if (!window.caches) { el.textContent = 'caché de modelos: no disponible en este navegador (se descargan en cada visita)'; return; }
  const est = await navigator.storage?.estimate?.().catch(() => null);
  const mb = b => `${Math.round(b / 1e6).toLocaleString()} MB`;
  const p = await Promise.resolve(navigator.storage?.persisted?.()).catch(() => false);
  el.textContent = 'caché de modelos: ' + (est ? `${mb(est.usage)} usados de ${mb(est.quota)} disponibles` : 'activa') +
    ` · persistente: ${p ? 'sí' : 'no (el navegador puede borrarla)'}`;
}

export function modelFetcher(meta) {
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
