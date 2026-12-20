// Pestaña Imágenes: G01 (sin redes). Pesos en image/g01.json, que genera web/export_image.py con MNIST.
const $ = s => document.querySelector(s);
const status = $('#g01-status');
const sel = $('#g01-digito');
sel.innerHTML = '<option value="-1">cualquiera</option>' +
  [...Array(10).keys()].map(d => `<option value="${d}">${d}</option>`).join('');

function normal() {  // Box–Muller
  return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
}

function muestraPCA(m, c) {
  const { media, L } = m.clases[c], k = m.k;
  const e = Array.from({ length: k }, normal);
  const z = media.map((mi, i) => { let s = mi; for (let j = 0; j <= i; j++) s += L[i][j] * e[j]; return s; });
  return m.mu.map((mu, px) => { let s = mu; for (let i = 0; i < k; i++) s += z[i] * m.W[i][px]; return s; });
}

const muestraIndep = m => m.p.map(p => (Math.random() < p ? 1 : 0));

function dibujar(img) {
  const cv = document.createElement('canvas');
  cv.width = cv.height = 28;
  cv.style.cssText = 'width:72px;height:72px;image-rendering:pixelated;border-radius:4px';
  const ctx = cv.getContext('2d'), data = ctx.createImageData(28, 28);
  img.forEach((v, i) => {
    const g = Math.round(255 * Math.min(1, Math.max(0, v)));
    data.data.set([g, g, g, 255], 4 * i);
  });
  ctx.putImageData(data, 0, 0);
  return cv;
}

fetch('image/g01.json').then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }).then(m => {
  $('#g01-k').textContent = m.k;
  status.textContent = `Entrenado con ${m.n_train.toLocaleString('es')} imágenes de MNIST.`;
  const generar = () => {
    const out = $('#g01-out'); out.innerHTML = '';
    const pca = $('#g01-modo').value === 'pca';
    sel.disabled = !pca;
    for (let n = 0; n < 10; n++) {
      const d = +sel.value < 0 ? Math.floor(Math.random() * 10) : +sel.value;
      out.appendChild(dibujar(pca ? muestraPCA(m, d) : muestraIndep(m)));
    }
  };
  $('#g01-gen').onclick = generar;
  $('#g01-modo').onchange = generar;
  sel.onchange = generar;
  generar();
}).catch(() => { status.textContent = 'Modelo no disponible (falta correr web/export_image.py).'; });

// G02: autoencoders lineal y con ReLU. Pesos en image/g02_k30.json (k = 30, reconstruir lo que dibujas) e image/g02.json
// (k = 2, mapa del latente), que genera web/export_image.py g02 con los mismos modelos y semillas del notebook G02.
// Todo se evalúa a mano en JS (sin TF.js): son capas densas.
const COLORES = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'];
const NOMBRES = { lineal: 'AE lineal', relu: 'AE con ReLU' };
const DESC = {
  lineal: ['= PCA', 'Sin activaciones: el codificador y el decodificador son una matriz de 784×784 de rango 30, y aprende el mismo subespacio que la PCA de G01.'],
  relu: ['no lineal', 'Capas 784 → 256 → 128 → 30 → 128 → 256 → 784 con ReLU entre medio: puede doblar el espacio y guardar más en los mismos 30 números.'],
};
const bytes = b64 => Uint8Array.from(atob(b64), ch => ch.charCodeAt(0));

function prepararCapas(capas) {
  return capas.map(c => {
    const W = c.escala  // int8 en base64, una escala por neurona de salida
      ? Float32Array.from(new Int8Array(bytes(c.W).buffer), (v, i) => v * c.escala[i % c.n_out])
      : Float32Array.from(c.W.flat());
    return { n_in: c.n_in, n_out: c.n_out, act: c.act, W, b: c.b };
  });
}

function forward(capas, x) {
  let a = x;
  for (const c of capas) {
    const out = Float32Array.from(c.b);
    for (let i = 0; i < c.n_in; i++) {
      const ai = a[i]; if (ai === 0) continue;
      const fila = i * c.n_out;
      for (let j = 0; j < c.n_out; j++) out[j] += ai * c.W[fila + j];
    }
    if (c.act === 'relu') for (let j = 0; j < c.n_out; j++) out[j] = Math.max(0, out[j]);
    else if (c.act === 'sigmoide') for (let j = 0; j < c.n_out; j++) out[j] = 1 / (1 + Math.exp(-out[j]));
    a = out;
  }
  return a;
}
const prepararModelo = m => ({ ...m, enc: prepararCapas(m.enc), dec: prepararCapas(m.dec) });

function pintar(cv, img) {  // imagen de 784 valores en un canvas de 28×28 (recortada a [0, 1])
  const ctx = cv.getContext('2d'), data = ctx.createImageData(28, 28);
  img.forEach((v, i) => { const g = Math.round(255 * Math.min(1, Math.max(0, v))); data.data.set([g, g, g, 255], 4 * i); });
  ctx.putImageData(data, 0, 0);
}

// --- Lienzo: lo que dibujas pasa a 28×28 como en MNIST (LeCun et al. 1998): el trazo cabe en una caja de 20×20
// conservando la proporción y se centra por su centro de masa en la imagen de 28×28.
const lienzo = $('#g02-lienzo'), lctx = lienzo.getContext('2d');
function borrarLienzo() { lctx.fillStyle = '#000'; lctx.fillRect(0, 0, lienzo.width, lienzo.height); }
borrarLienzo();

function aMnist() {
  const W = lienzo.width, H = lienzo.height, d = lctx.getImageData(0, 0, W, H).data;
  let x0 = W, y0 = H, x1 = -1, y1 = -1;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (d[4 * (y * W + x)] > 20) {
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  if (x1 < 0) return null;
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1, s = 20 / Math.max(bw, bh);
  const t = document.createElement('canvas'); t.width = t.height = 28;
  const tc = t.getContext('2d'); tc.fillStyle = '#000'; tc.fillRect(0, 0, 28, 28); tc.imageSmoothingQuality = 'high';
  tc.drawImage(lienzo, x0, y0, bw, bh, 14 - bw * s / 2, 14 - bh * s / 2, bw * s, bh * s);
  const g = tc.getImageData(0, 0, 28, 28).data, img = new Float32Array(784);
  let m = 0, cx = 0, cy = 0;
  for (let i = 0; i < 784; i++) { const v = g[4 * i] / 255; img[i] = v; m += v; cx += v * (i % 28); cy += v * Math.floor(i / 28); }
  const dx = Math.round(13.5 - cx / m), dy = Math.round(13.5 - cy / m), out = new Float32Array(784);
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    const sx = x - dx, sy = y - dy;
    if (sx >= 0 && sx < 28 && sy >= 0 && sy < 28) out[y * 28 + x] = img[sy * 28 + sx];
  }
  return out;
}

const oyentes = [];  // quien quiera enterarse de una entrada nueva (las tarjetas de k = 30 y el mapa de k = 2)
let entrada = null, pendiente = false;
function nuevaEntrada(x) {
  entrada = x;
  pintar($('#g02-entrada'), x || new Float32Array(784));
  oyentes.forEach(f => f(x));
}
function desdeLienzo() {
  if (pendiente) return;
  pendiente = true;
  requestAnimationFrame(() => { pendiente = false; nuevaEntrada(aMnist()); });
}

let dibujando = false, ultimo = null;
const punto = e => { const r = lienzo.getBoundingClientRect(); return [(e.clientX - r.left) * lienzo.width / r.width, (e.clientY - r.top) * lienzo.height / r.height]; };
lienzo.addEventListener('pointerdown', e => { dibujando = true; ultimo = punto(e); lienzo.setPointerCapture(e.pointerId); });
lienzo.addEventListener('pointermove', e => {
  if (!dibujando) return;
  const p = punto(e);
  lctx.strokeStyle = '#fff'; lctx.lineWidth = 22; lctx.lineCap = lctx.lineJoin = 'round';
  lctx.beginPath(); lctx.moveTo(...ultimo); lctx.lineTo(...p); lctx.stroke();
  ultimo = p; desdeLienzo();
});
const soltar = () => { if (dibujando) { dibujando = false; desdeLienzo(); } };
lienzo.addEventListener('pointerup', soltar);
lienzo.addEventListener('pointercancel', soltar);
$('#g02-borrar').onclick = () => { borrarLienzo(); nuevaEntrada(null); };

// --- k = 30: una tarjeta por modelo, como los modelos de la pestaña Lenguaje
const st2 = $('#g02-status');
fetch('image/g02_k30.json').then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }).then(datos => {
  const modelos = Object.entries(datos.modelos).map(([id, m]) => [id, prepararModelo(m)]);
  const grid = $('#g02-modelos');
  for (const [id, m] of modelos) {
    const el = document.createElement('article'); el.className = 'card';
    el.innerHTML = `
      <header><b>${NOMBRES[id]} · k = ${m.k}</b><span class="tag">${DESC[id][0]}</span></header>
      <p class="meta">${m.params.toLocaleString('es')} parámetros · error de reconstrucción en test ${m.mse_test} · ${DESC[id][1]}</p>
      <div style="display:flex;gap:14px;align-items:center">
        <canvas width="28" height="28" style="width:112px;height:112px;image-rendering:pixelated;border-radius:6px;background:#000"></canvas>
        <p class="meta" style="margin:0" id="g02-err-${id}">Dibuja un dígito para ver su reconstrucción.</p>
      </div>`;
    grid.appendChild(el);
    const cv = el.querySelector('canvas');
    oyentes.push(x => {
      if (!x) { pintar(cv, new Float32Array(784)); $(`#g02-err-${id}`).textContent = 'Dibuja un dígito para ver su reconstrucción.'; return; }
      const z = forward(m.enc, x), xh = forward(m.dec, z);
      let e = 0; for (let i = 0; i < 784; i++) e += (xh[i] - x[i]) ** 2;
      pintar(cv, xh);
      $(`#g02-err-${id}`).textContent = `Error de esta imagen: ${(e / 784).toFixed(4)} (en el test, en promedio: ${m.mse_test})`;
    });
  }
  const ej = bytes(datos.ejemplos);
  $('#g02-ejemplo').onclick = () => {
    const n = Math.floor(Math.random() * datos.etiquetas.length);
    const x = Float32Array.from(ej.subarray(784 * n, 784 * (n + 1)), v => v / 255);
    const t = document.createElement('canvas'); t.width = t.height = 28; pintar(t, x);   // se ve en el lienzo, pero entra tal cual
    lctx.imageSmoothingEnabled = false; lctx.drawImage(t, 0, 0, lienzo.width, lienzo.height); lctx.imageSmoothingEnabled = true;
    nuevaEntrada(x);
  };
  st2.textContent = `Entrenados con ${datos.n_train.toLocaleString('es')} imágenes de MNIST.`;
  if (entrada) nuevaEntrada(entrada); else $('#g02-ejemplo').click();
}).catch(() => { st2.textContent = 'Modelos no disponibles (falta correr web/export_image.py g02).'; });

// --- k = 2: mapa del latente, con el modelo elegido
const stMapa = $('#g02-mapa-status');
fetch('image/g02.json').then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }).then(datos => {
  const modelos = Object.fromEntries(Object.entries(datos.modelos).map(([id, m]) => [id, prepararModelo(m)]));
  const mapa = $('#g02-mapa'), ctx = mapa.getContext('2d'), S = mapa.width, pad = 8;
  const zoom = $('#g02-zoom');
  let m, fondo, aPx, aZ, marcas = [], actual = null;

  const elegir = id => {
    m = modelos[id];
    const [lo0, lo1] = m.lo, [hi0, hi1] = m.hi;
    aPx = z => [pad + (z[0] - lo0) / (hi0 - lo0) * (S - 2 * pad), S - pad - (z[1] - lo1) / (hi1 - lo1) * (S - 2 * pad)];
    aZ = (px, py) => [lo0 + (px - pad) / (S - 2 * pad) * (hi0 - lo0), lo1 + (S - pad - py) / (S - 2 * pad) * (hi1 - lo1)];
    fondo = document.createElement('canvas'); fondo.width = fondo.height = S;   // los 2000 códigos, para redibujar encima
    const f = fondo.getContext('2d'); f.globalAlpha = 0.6;
    m.puntos.forEach((z, i) => { const [x, y] = aPx(z); f.fillStyle = COLORES[datos.digitos[i]]; f.fillRect(x - 1.5, y - 1.5, 3, 3); });
    marcas = []; $('#g02-out').innerHTML = '';
    stMapa.textContent = `${NOMBRES[id]} con k = 2 · error de reconstrucción en test ${m.mse_test} (PCA con 2 componentes: 0.0557).`;
    mostrar(entrada ? forward(m.enc, entrada) : m.puntos[0]);
  };

  const redibujar = () => {
    ctx.clearRect(0, 0, S, S); ctx.drawImage(fondo, 0, 0);
    ctx.lineWidth = 2.5; ctx.strokeStyle = getComputedStyle(document.body).color;
    const cruz = ([x, y], r) => { ctx.beginPath(); ctx.moveTo(x - r, y - r); ctx.lineTo(x + r, y + r); ctx.moveTo(x + r, y - r); ctx.lineTo(x - r, y + r); ctx.stroke(); };
    marcas.forEach(z => cruz(aPx(z), 5));
    if (actual) { ctx.beginPath(); ctx.arc(...aPx(actual), 7, 0, 2 * Math.PI); ctx.stroke(); }
  };
  function mostrar(z) {
    pintar(zoom, forward(m.dec, z));
    $('#g02-z').textContent = `z = (${z[0].toFixed(1)}, ${z[1].toFixed(1)})`;
    actual = z; redibujar();
  }
  const desdeEvento = e => {
    const r = mapa.getBoundingClientRect();
    mostrar(aZ((e.clientX - r.left) * S / r.width, (e.clientY - r.top) * S / r.height));
  };
  mapa.addEventListener('pointermove', desdeEvento);
  mapa.addEventListener('pointerdown', desdeEvento);
  oyentes.push(x => { if (x) mostrar(forward(m.enc, x)); });   // tu dígito: dónde cae en el latente

  $('#g02-leyenda').innerHTML = COLORES.map((c, d) => `<span><span style="color:${c}">●</span> ${d}</span>`).join('');
  $('#g02-mapa-modelo').onchange = e => elegir(e.target.value);
  $('#g02-sortear').onclick = () => {
    const out = $('#g02-out'); out.innerHTML = ''; marcas = [];
    for (let n = 0; n < 10; n++) {
      const z = [m.lo[0] + Math.random() * (m.hi[0] - m.lo[0]), m.lo[1] + Math.random() * (m.hi[1] - m.lo[1])];
      marcas.push(z); out.appendChild(dibujar(forward(m.dec, z)));
    }
    redibujar();
  };
  elegir($('#g02-mapa-modelo').value);
}).catch(() => { stMapa.textContent = 'Modelo no disponible (falta correr web/export_image.py g02).'; });
