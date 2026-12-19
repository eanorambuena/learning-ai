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
