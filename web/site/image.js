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

// G02 (autoencoder con ReLU, latente de 2 números). Pesos del decodificador en image/g02.json, que genera
// web/export_image.py g02 con el mismo modelo y semilla del notebook G02. Se decodifica a mano en JS (sin TF.js).
const COLORES = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'];
const st2 = $('#g02-status');

function capasG02(m) {
  return m.capas.map(c => {
    let W;
    if (c.escala) {  // int8 en base64, una escala por neurona de salida
      const q = new Int8Array(Uint8Array.from(atob(c.W), ch => ch.charCodeAt(0)).buffer);
      W = Float32Array.from(q, (v, i) => v * c.escala[i % c.n_out]);
    } else {
      W = Float32Array.from(c.W.flat());
    }
    return { n_in: c.n_in, n_out: c.n_out, W, b: c.b };
  });
}

function decodificar(capas, z) {
  let a = z;
  capas.forEach((c, l) => {
    const out = Float32Array.from(c.b);
    for (let i = 0; i < c.n_in; i++) {
      const ai = a[i]; if (ai === 0) continue;
      const fila = i * c.n_out;
      for (let j = 0; j < c.n_out; j++) out[j] += ai * c.W[fila + j];
    }
    const ultima = l === capas.length - 1;
    for (let j = 0; j < c.n_out; j++) out[j] = ultima ? 1 / (1 + Math.exp(-out[j])) : Math.max(0, out[j]);  // ReLU, sigmoide al final
    a = out;
  });
  return a;
}

fetch('image/g02.json').then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }).then(m => {
  const capas = capasG02(m);
  const mapa = $('#g02-mapa'), ctx = mapa.getContext('2d'), S = mapa.width, pad = 8;
  const [lo0, lo1] = m.lo, [hi0, hi1] = m.hi;
  const aPx = z => [pad + (z[0] - lo0) / (hi0 - lo0) * (S - 2 * pad), S - pad - (z[1] - lo1) / (hi1 - lo1) * (S - 2 * pad)];
  const aZ = (px, py) => [lo0 + (px - pad) / (S - 2 * pad) * (hi0 - lo0), lo1 + (S - pad - py) / (S - 2 * pad) * (hi1 - lo1)];

  // fondo con los 2000 códigos, guardado para redibujar encima
  const fondo = document.createElement('canvas'); fondo.width = fondo.height = S;
  const f = fondo.getContext('2d');
  m.puntos.forEach((z, i) => {
    const [x, y] = aPx(z);
    f.fillStyle = COLORES[m.digitos[i]]; f.globalAlpha = 0.6;
    f.fillRect(x - 1.5, y - 1.5, 3, 3);
  });
  const marcas = [];
  const redibujar = actual => {
    ctx.clearRect(0, 0, S, S); ctx.drawImage(fondo, 0, 0);
    ctx.lineWidth = 2.5; ctx.strokeStyle = getComputedStyle(document.body).color;
    const cruz = ([x, y], r) => { ctx.beginPath(); ctx.moveTo(x - r, y - r); ctx.lineTo(x + r, y + r); ctx.moveTo(x + r, y - r); ctx.lineTo(x - r, y + r); ctx.stroke(); };
    marcas.forEach(z => cruz(aPx(z), 5));
    if (actual) { ctx.beginPath(); ctx.arc(...aPx(actual), 7, 0, 2 * Math.PI); ctx.stroke(); }
  };

  const zoom = $('#g02-zoom').getContext('2d');
  const mostrar = z => {
    const img = decodificar(capas, z), data = zoom.createImageData(28, 28);
    img.forEach((v, i) => { const g = Math.round(255 * v); data.data.set([g, g, g, 255], 4 * i); });
    zoom.putImageData(data, 0, 0);
    $('#g02-z').textContent = `z = (${z[0].toFixed(1)}, ${z[1].toFixed(1)})`;
    redibujar(z);
  };
  const desdeEvento = e => {
    const r = mapa.getBoundingClientRect();
    mostrar(aZ((e.clientX - r.left) * S / r.width, (e.clientY - r.top) * S / r.height));
  };
  mapa.addEventListener('pointermove', desdeEvento);
  mapa.addEventListener('pointerdown', desdeEvento);

  $('#g02-leyenda').innerHTML = COLORES.map((c, d) => `<span><span style="color:${c}">●</span> ${d}</span>`).join('');
  $('#g02-sortear').onclick = () => {
    const out = $('#g02-out'); out.innerHTML = ''; marcas.length = 0;
    for (let n = 0; n < 10; n++) {
      const z = [lo0 + Math.random() * (hi0 - lo0), lo1 + Math.random() * (hi1 - lo1)];
      marcas.push(z); out.appendChild(dibujar(decodificar(capas, z)));
    }
    redibujar();
  };
  st2.textContent = `Entrenado con ${m.n_train.toLocaleString('es')} imágenes de MNIST · error de reconstrucción en test ${m.mse_test} (PCA con 2 componentes: 0.0557).`;
  mostrar(m.puntos[0]);
}).catch(() => { st2.textContent = 'Modelo no disponible (falta correr web/export_image.py g02).'; });
