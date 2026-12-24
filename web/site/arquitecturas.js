// Explorador de arquitecturas: un catálogo de los modelos, con los datos sacados de las celdas de hiperparámetros y del
// modelo de cada notebook, y un diagrama SVG por modelo generado desde ese catálogo. Así cada diagrama refleja lo que
// cambia de verdad (post/pre-norm, LayerNorm/RMSNorm, posición sinusoidal/RoPE, ReLU/SwiGLU/MoE, cuello de botella,
// salida atada), y al comparar dos modelos se marcan los componentes y los hiperparámetros distintos.

const NB = 'https://github.com/eanorambuena/learning-ai/blob/main/notebooks/nlp/';
const W2V_VOCAB = 9204;   // palabras de Word2Vec v4 (Ezeiza le suma <unk>)
const BPE_VOCAB = 8192;

// ---------- catálogo ----------
// norm: 'ln' | 'rms'; normPos: 'post' | 'pre'; pos: 'sin' | 'rope'; act: 'relu' | 'swiglu'; out: 'dense' | 'tied'
// table: dimensión de la tabla de embedding (128 con proyección a d = cuello de botella; d = completa)
const flor = { family: 'Florianópolis', tokens: 'bpe', vocab: BPE_VOCAB, window: 256, heads: 8, norm: 'ln', normPos: 'pre',
  pos: 'sin', act: 'relu', out: 'tied' };
const biscay = { ...flor, family: 'Biscay', d: 640, heads: 10, layers: 8, ff: 1920, table: 640, scale: true, finalNorm: true,
  dropout: 0 };
const biscay3 = { ...biscay, norm: 'rms', pos: 'rope', act: 'swiglu', ff: 1280 };
const MOE = { top: 1, cap: 1.25, aux: 0.01, z: 1e-3 };

const MODELS = [
  { id: 'santiago_v5', name: 'Santiago v5', family: 'Santiago', nb: '23_v3_santiago_mini_transformer_v4_teacherforcing.ipynb',
    tokens: 'w2v', vocab: W2V_VOCAB, window: 32, d: 128, table: 128, layers: 3, heads: 4, ff: 128, act: 'relu',
    norm: 'ln', normPos: 'post', pos: 'sin', out: 'dense', dropout: 0.1, params: 2662644,
    data: 'WikiText-103 (5M caracteres)', status: 'entrenado',
    change: 'Mini transformer post-norm, como el paper original (la norma va después de cada suma residual). Usa embeddings de Word2Vec y una capa Dense de salida con pesos propios.' },
  { id: 'andes_v4', name: 'Andes v4', family: 'Andes', nb: '24_v4_andes2.8Mparams_20Mchars_mixedFP16.ipynb',
    tokens: 'w2v', vocab: W2V_VOCAB, window: 32, d: 128, table: 128, layers: 4, heads: 4, ff: 128, act: 'relu',
    norm: 'ln', normPos: 'pre', pos: 'sin', out: 'dense', dropout: 0.2, params: 2761716,
    data: 'WikiText-103 (20M caracteres)', status: 'entrenado',
    change: 'Pasa a pre-norm (la norma antes de la atención y de la FFN, sin tocar el camino residual) y a 4 capas: entrena más estable.' },
  { id: 'ezeiza_v4', name: 'Ezeiza v4', family: 'Ezeiza', nb: '26_v4_ezeiza6Mparams_200Mchars.ipynb',
    tokens: 'w2v', vocab: W2V_VOCAB + 1, window: 256, d: 320, table: 128, layers: 6, heads: 8, ff: 640, act: 'relu',
    norm: 'ln', normPos: 'pre', pos: 'sin', out: 'tied', dropout: 0.2, params: 6198325,
    data: 'WikiText-103 (200M caracteres)', status: 'entrenado',
    change: 'Más ancho (320) y más profundo (6 capas). Proyecta Word2Vec de 128 a 320 y ata la salida a la tabla de embedding (weight tying), con un token <unk> nuevo.' },
  { ...flor, id: 'florianopolis', name: 'Florianópolis v1', nb: '27_florianopolis6Mparams_200Mchars.ipynb',
    d: 320, table: 128, layers: 6, ff: 640, dropout: 0.2, params: 6067648, data: 'WikiText-103 (200M caracteres)', status: 'entrenado',
    change: 'Cambia las palabras por BPE a nivel de bytes (8192 tokens): ya no existe <unk>. Mantiene la tabla de 128 con proyección (cuello de botella).' },
  { ...flor, id: 'florianopolis_v2', name: 'Florianópolis v2', nb: '27_v2_florianopolis9Mparams_200Mchars.ipynb',
    d: 448, table: 128, layers: 6, ff: 1344, dropout: 0.1, params: 13235648, data: 'WikiText-103 (200M caracteres)', status: 'entrenado',
    change: 'Más ancho: 448 dimensiones y FFN de 1344 (3×).' },
  { ...flor, id: 'florianopolis_v3', name: 'Florianópolis v3', nb: '27_v3_florianopolis9Mparams_400Mchars.ipynb',
    d: 360, table: 128, layers: 6, ff: 1080, dropout: 0.1, params: 8942568, data: 'WikiText-103 (400M caracteres)', status: 'entrenado',
    change: 'Ancho 360 y el doble de datos.' },
  { ...flor, id: 'florianopolis_v4', name: 'Florianópolis v4', nb: '27_v4_florianopolis11Mparams_518Mchars.ipynb',
    d: 360, table: 360, scale: true, finalNorm: true, layers: 6, ff: 1080, dropout: 0, params: 10751312,
    data: 'WikiText-103 completo (518M caracteres)', status: 'entrenado',
    change: 'Quita el cuello de botella de 128: la tabla pasa a la dimensión completa y se escala ×√d. Agrega LayerNorm final, saca el dropout y entrena con AdamW y warmup.' },
  { ...flor, id: 'florianopolis_v5', name: 'Florianópolis v5', nb: '27_v5_florianopolis20Mparams_518Mchars.ipynb',
    d: 448, table: 448, scale: true, finalNorm: true, layers: 8, ff: 1344, dropout: 0, params: 19764096,
    data: 'WikiText-103 completo (518M caracteres)', status: 'entrenado',
    change: '8 capas y ancho 448 (~20M parámetros), entrenado en bf16.' },
  { ...flor, id: 'florianopolis_v5_es', name: 'Florianópolis v5-ES', nb: '32_florianopolis_v5_es_20Mparams.ipynb',
    d: 448, table: 448, scale: true, finalNorm: true, layers: 8, ff: 1344, dropout: 0, params: 19764096,
    data: 'Wikipedia en español', status: 'entrenado',
    change: 'Florianópolis v5 entrenado en español, con su propio BPE.' },
  { ...biscay, id: 'biscay', name: 'Biscay v1', nb: '30_biscay38Mparams_wiki_fineweb.ipynb', params: 38061312,
    data: 'WikiText-103 + FineWeb-Edu (1,7B caracteres)', status: 'entrenado',
    change: 'Escala a 640 dimensiones (10 cabezas de 64) y suma texto educativo de FineWeb-Edu.' },
  { ...biscay, id: 'biscay_v2', name: 'Biscay v2', nb: '31_biscay_v2_38Mparams_annealing.ipynb', params: 38061312,
    data: 'WikiText-103 + FineWeb-Edu (2,9B caracteres), annealing 70% Wiki', status: 'entrenado',
    change: 'Misma arquitectura que v1: cambia solo el entrenamiento (1 epoch con annealing, terminando con WikiText).' },
  { ...biscay, id: 'biscay_es', name: 'Biscay-ES', nb: '33_biscay_es_38Mparams.ipynb', params: 38061312,
    data: 'Wikipedia en español', status: 'entrenado', change: 'Biscay v1 en español.' },
  { ...biscay, id: 'schiphol', name: 'Schiphol v1', family: 'Schiphol', nb: '34_schiphol63Mparams.ipynb',
    d: 768, heads: 12, ff: 3072, params: 63e6, approx: true, data: 'WikiText-103 + FineWeb-Edu', status: 'detenido',
    change: 'Ancho 768 y FFN 4× como el Transformer Base (~63M). Se detuvo porque la loss se estancó en ~6,0: LR y warmup demasiado agresivos para ese ancho.' },
  { ...biscay3, id: 'biscay_v3', name: 'Biscay v3', nb: '35_biscay_v3_38Mparams_rope_rmsnorm_swiglu.ipynb', params: 38029952,
    data: 'igual que Biscay v2', status: 'entrenado',
    change: 'Moderniza el bloque con los mismos parámetros que v2: RoPE (la posición entra rotando Q y K dentro de la atención) en vez de posición sinusoidal sumada, RMSNorm en vez de LayerNorm y SwiGLU en vez de ReLU.' },
  { ...biscay3, id: 'schiphol_v2', name: 'Schiphol v2', family: 'Schiphol', nb: '37_schiphol_v2_38Mparams_moe.ipynb',
    moe: { ...MOE, experts: 8 }, params: 175696512, active: 38070912, data: 'igual que Biscay v2', status: 'entrenado',
    change: 'Biscay v3 idéntico, salvo que la FFN de cada capa es un Mixture of Experts: 8 expertos SwiGLU y un router que manda cada token a uno solo (top-1). Tiene ~176M parámetros totales, pero el cómputo por token es el de Biscay v3 (~38M activos).' },
  { ...biscay3, id: 'schiphol_v3', name: 'Schiphol v3', family: 'Schiphol', nb: '38_schiphol_v3_moe.ipynb',
    moe: { ...MOE, experts: 12 }, params: 254e6, active: 38e6, approx: true, data: 'igual que Biscay v2', status: 'sin resultados aún',
    change: 'Schiphol v2 con 12 expertos por capa: ~254M parámetros totales y el mismo cómputo por token (~38M activos).' },
  { id: 'vero_v0', name: 'Vero v0', family: 'Vero', nb: '36_vero_v0_attention_is_all_you_need.ipynb', encdec: true,
    tokens: 'bpe', vocab: 37000, window: 128, d: 512, table: 512, scale: true, layers: 6, heads: 8, ff: 2048, act: 'relu',
    norm: 'ln', normPos: 'post', pos: 'sin', out: 'tied', dropout: 0.1, params: 65e6, approx: true,
    data: 'en→es: Europarl, News Commentary y ONU (4,5M pares)', status: 'sin resultados aún',
    change: 'Traductor: réplica literal del Transformer Base de Attention Is All You Need. Encoder y decoder de 6 capas post-norm, atención cruzada en el decoder, un embedding compartido ×√d atado a la salida, label smoothing 0,1 y beam search de 4.' },
];

// ---------- explicación de cada tipo de componente (tooltip) ----------
const KIND = {
  io: 'Entrada o salida del modelo.',
  emb: 'Tabla de embedding: un vector aprendido por token.',
  pe: 'Posición: el orden de los tokens no lo ve la atención por sí sola.',
  ln: 'LayerNorm (Ba et al. 2016): resta la media y divide por la desviación de cada vector, con escala y sesgo aprendidos.',
  rms: 'RMSNorm (Zhang & Sennrich 2019): solo divide por la raíz de la media de los cuadrados, sin restar la media ni sesgo. Más simple y barata que LayerNorm.',
  attn: 'Atención multi-cabeza: cada token mira a los anteriores (causal) y mezcla su información.',
  ffn: 'FFN: dos capas densas con ReLU en medio, aplicadas a cada token por separado.',
  glu: 'SwiGLU (Shazeer 2020): W₂(SiLU(W₁x) ⊙ W₃x). Una compuerta multiplicativa; con 2/3 del ancho tiene los mismos parámetros que la FFN ReLU.',
  moe: 'Mixture of Experts (Switch, Fedus et al. 2021): un router elige 1 de E expertos por token. Los parámetros crecen ×E, pero el cómputo por token es el de una FFN.',
  out: 'Capa de salida: un logit por token del vocabulario.',
};

// ---------- pasos del diagrama ----------
// Cada nodo lleva una clave estable (para emparejarlo al comparar) y su texto visible (si difiere, se marca).
const box = (key, kind, label, sub = '', extra = {}) => ({ t: 'box', key, kind, label, sub, ...extra });
const fmt = n => n.toLocaleString('es-CL');
const short = n => n >= 1e6 ? `${(n / 1e6).toFixed(n >= 1e8 ? 0 : 1).replace('.', ',').replace(/,0$/, '')}M` : `${Math.round(n / 1e3)}K`;
const normName = m => m.norm === 'rms' ? 'RMSNorm' : 'LayerNorm';

function attnBox(m, key = 'attn', label = 'Atención causal') {
  const hd = m.d / m.heads;
  const sub = m.pos === 'rope' ? 'Q K V O sin sesgo · RoPE en Q y K' : 'Q K V O';
  return box(key, 'attn', `${label} · ${m.heads}×${hd}`, sub, m.pos === 'rope' ? { pill: 'RoPE' } : {});
}

function ffnStep(m) {
  if (m.moe) return { t: 'moe', key: 'ffn', kind: 'moe', m,
    label: `MoE · ${m.moe.experts} expertos SwiGLU · top-${m.moe.top}`,
    sub: `experto ${m.d}→${m.ff}→${m.d} · cap. ${String(m.moe.cap).replace('.', ',')}`,
    foot: `pérdidas: balanceo ${String(m.moe.aux).replace('.', ',')} · z-loss 1e-3` };
  if (m.act === 'swiglu') return { t: 'glu', key: 'ffn', kind: 'glu', label: `SwiGLU · ${m.d}→${m.ff}→${m.d}`, sub: 'sin sesgo' };
  return box('ffn', 'ffn', `FFN ReLU · ${m.d}→${m.ff}→${m.d}`, m.dropout ? `dropout ${String(m.dropout).replace('.', ',')}` : 'sin dropout');
}

function blockSteps(m, { attn = attnBox(m), cross = null } = {}) {
  const k = m.norm;
  const n = i => box('n' + i, k, normName(m), m.normPos === 'pre' ? 'antes de la subcapa' : 'después de la suma');
  const sub = [[attn]];
  if (cross) sub.push([cross]);
  sub.push([ffnStep(m)]);
  const out = [];
  sub.forEach(([s], i) => {
    if (m.normPos === 'pre') out.push({ t: 'res' }, n(i + 1), s, { t: 'add' });
    else out.push({ t: 'res' }, s, { t: 'add' }, n(i + 1));
  });
  return out;
}

function embedSteps(m, p = '') {
  const s = [];
  const vocab = short(m.vocab);
  if (m.table !== m.d) {
    s.push(box(p + 'emb', 'emb', `Embedding ${vocab}×${m.table}`, m.tokens === 'w2v' ? 'inicializado con Word2Vec' : 'tabla chica'));
    s.push(box(p + 'proj', 'emb', `Proyección ${m.table}→${m.d}`, 'cuello de botella'));
  } else {
    const parts = [m.tokens === 'w2v' ? 'Word2Vec entrenable' : '', m.scale ? '×√d' : '', m.encdec ? 'compartido en/es' : ''].filter(Boolean);
    s.push(box(p + 'emb', 'emb', `Embedding ${vocab}×${m.d}`, parts.join(' · ')));
  }
  if (m.pos === 'sin') s.push(box(p + 'pe', 'pe', '+ posición sinusoidal', 'sumada a la entrada'));
  return s;
}

function outSteps(m) {
  const s = [];
  if (m.finalNorm) s.push(box('fnorm', m.norm, `${normName(m)} final`, 'tras el último bloque'));
  if (m.table !== m.d) s.push(box('oproj', 'emb', `Proyección ${m.d}→${m.table}`, 'vuelve a la tabla'));
  s.push(m.out === 'tied'
    ? box('out', 'out', `Salida atada · Eᵀ (${short(m.vocab)})`, 'misma tabla del embedding')
    : box('out', 'out', `Dense ${m.d}→${short(m.vocab)}`, 'pesos propios, sin atar'));
  s.push(box('soft', 'io', 'softmax → siguiente token', m.encdec ? 'beam search de 4' : ''));
  return s;
}

function columns(m) {
  if (!m.encdec) {
    return [[
      box('in', 'io', m.tokens === 'w2v' ? 'Palabras' : 'Tokens BPE', `vocab ${fmt(m.vocab)} · ventana ${m.window}`),
      ...embedSteps(m),
      { t: 'block', key: 'block', n: m.layers, steps: blockSteps(m) },
      ...outSteps(m),
    ]];
  }
  const enc = [
    box('enc.in', 'io', 'Oración en inglés', `BPE conjunto ${short(m.vocab)} · ≤ ${m.window}`),
    ...embedSteps(m, 'enc.'),
    { t: 'block', key: 'enc.block', title: 'Encoder', n: m.layers, steps: blockSteps(m, { attn: attnBox(m, 'enc.attn', 'Atención') }), anchor: 'enc' },
  ].map(s => s.t === 'block' ? { ...s, steps: s.steps.map(x => x.key ? { ...x, key: x.key.startsWith('enc.') ? x.key : 'enc.' + x.key } : x) } : s);
  const dec = [
    box('in', 'io', 'Traducción hasta t', 'desplazada un token'),
    ...embedSteps(m),
    { t: 'block', key: 'block', title: 'Decoder', n: m.layers,
      steps: blockSteps(m, { cross: box('cross', 'attn', `Atención cruzada · ${m.heads}×${m.d / m.heads}`, 'Q del decoder · K, V del encoder', { target: 'enc' }) }) },
    ...outSteps(m),
  ];
  return [enc, dec];
}

// ---------- dibujo ----------
const BW = 236, BH = 40, GAP = 16, PAD = 14, COLW = BW + 2 * PAD + 40;
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const sig = s => JSON.stringify([s.label, s.sub, s.foot, s.pill, s.n, s.title]);

function nodeHeight(s) {
  return s.t === 'moe' ? 114 : s.t === 'glu' ? 78 : s.t === 'add' ? 18 : s.t === 'res' ? 0 : BH;
}

// Dibuja una columna de pasos centrada en cx desde y; devuelve el SVG y la y final. `diff(key, sig)` dice si se marca.
function drawColumn(steps, cx, y, ctx) {
  let svg = '';
  const res = [];
  let prevBottom = null;
  const arrow = top => { if (prevBottom !== null) svg += `<line class="edge" x1="${cx}" y1="${prevBottom}" x2="${cx}" y2="${top - 2}" marker-end="url(#ah-${ctx.uid})"/>`; };
  for (const s of steps) {
    if (s.t === 'res') { res.push(prevBottom === null ? y - 8 : prevBottom + GAP / 2); continue; }
    if (s.t === 'block') {
      const top = y + (prevBottom === null ? 0 : GAP);
      arrow(top);
      const inner = drawColumn(s.steps, cx, top + 30, ctx);
      const h = inner.y + PAD - top;
      const d = ctx.diff(s.key, sig(s)) ? ' diff' : '';
      svg += `<g class="block${d}"><title>Se repite ${s.n} veces: la salida de una capa es la entrada de la siguiente.</title>` +
        `<rect x="${cx - BW / 2 - PAD - 18}" y="${top}" width="${BW + 2 * PAD + 36}" height="${h}" rx="12"/>` +
        `<text class="bt" x="${cx - BW / 2 - PAD - 8}" y="${top + 19}">${esc(s.title ? s.title + ' · ' : '')}bloque × ${s.n}</text></g>` +
        `<line class="edge" x1="${cx}" y1="${top}" x2="${cx}" y2="${top + 28}" marker-end="url(#ah-${ctx.uid})"/>` +
        `<line class="edge" x1="${cx}" y1="${inner.y}" x2="${cx}" y2="${top + h}"/>` + inner.svg;
      if (s.anchor) ctx.anchors[s.anchor] = { x: cx + BW / 2 + PAD + 18, y: top + h / 2 };
      y = top + h; prevBottom = y; continue;
    }
    if (s.t === 'add') {
      const top = y + GAP / 2;
      arrow(top);
      const cy = top + 9, from = res.pop(), rx = cx + BW / 2 + 12;
      svg += `<path class="res" d="M${cx} ${from} H${rx} V${cy} H${cx + 11}" marker-end="url(#ah-${ctx.uid})"/>` +
        `<g class="add"><title>Conexión residual: suma la entrada de la subcapa a su salida.</title><circle cx="${cx}" cy="${cy}" r="9"/>` +
        `<path d="M${cx - 5} ${cy}h10M${cx} ${cy - 5}v10"/></g>`;
      y = top + 18; prevBottom = y; continue;
    }
    const top = y + (prevBottom === null ? 0 : GAP);
    arrow(top);
    const h = nodeHeight(s), x = cx - BW / 2;
    const d = ctx.diff(s.key, sig(s));
    svg += `<g class="node k-${s.kind}${d ? ' diff' : ''}"><title>${esc(KIND[s.kind])}</title>` +
      `<rect class="nb" x="${x}" y="${top}" width="${BW}" height="${h}" rx="7"/>` +
      (d ? `<text class="neq" x="${x - 8}" y="${top + 17}" text-anchor="end">≠</text>` : '') +
      `<text class="lb" x="${cx}" y="${top + 17}" text-anchor="middle">${esc(s.label)}</text>` +
      (s.sub ? `<text class="sb" x="${cx}" y="${top + 32}" text-anchor="middle">${esc(s.sub)}</text>` : '');
    if (s.pill) svg += `<g class="pill"><rect x="${x + BW - 44}" y="${top - 8}" width="40" height="16" rx="8"/>` +
      `<text x="${x + BW - 24}" y="${top + 4}" text-anchor="middle">${esc(s.pill)}</text></g>`;
    if (s.t === 'glu') svg += gluInner(cx, top + 40);
    if (s.t === 'moe') svg += moeInner(s, cx, top + 38, ctx);
    svg += '</g>';
    if (s.target) ctx.links.push({ from: s.target, x: x, y: top + h / 2 });
    y = top + h; prevBottom = y;
  }
  return { svg, y };
}

function gluInner(cx, y) {
  const w = 58, g = 14, x0 = cx - (3 * w + 2 * g + 10) / 2;
  const mini = (x, t) => `<rect class="mini" x="${x}" y="${y}" width="${w}" height="24" rx="4"/><text class="mt" x="${x + w / 2}" y="${y + 16}" text-anchor="middle">${t}</text>`;
  return mini(x0, 'SiLU(W₁x)') + `<text class="op" x="${x0 + w + g / 2}" y="${y + 17}" text-anchor="middle">⊙</text>` +
    mini(x0 + w + g, 'W₃x') + `<text class="op" x="${x0 + 2 * w + g + 12}" y="${y + 17}" text-anchor="middle">→</text>` +
    mini(x0 + 2 * w + 2 * g + 10, 'W₂');
}

function moeInner(s, cx, y, ctx) {
  const E = s.m.moe.experts, ex = BW - 24, w = Math.min(16, (ex - (E - 1) * 3) / E), span = E * w + (E - 1) * 3;
  const x0 = cx - span / 2, ry = y + 4, ey = y + 36, act = 2 % E;   // un experto encendido de ejemplo
  let g = `<rect class="mini" x="${cx - 26}" y="${ry}" width="52" height="16" rx="4"/><text class="mt" x="${cx}" y="${ry + 12}" text-anchor="middle">router</text>`;
  for (let i = 0; i < E; i++) {
    const ex0 = x0 + i * (w + 3);
    g += `<line class="${i === act ? 'fan on' : 'fan'}" x1="${cx}" y1="${ry + 16}" x2="${ex0 + w / 2}" y2="${ey}"/>` +
      `<rect class="${i === act ? 'exp on' : 'exp'}" x="${ex0}" y="${ey}" width="${w}" height="18" rx="3"/>`;
  }
  g += `<text class="sb" x="${cx}" y="${ey + 32}" text-anchor="middle">${esc(s.foot)}</text>`;
  return g;
}

function diagram(m, diff = () => false) {
  const cols = columns(m);
  const uid = m.id + Math.random().toString(36).slice(2, 7);
  const ctx = { uid, diff, anchors: {}, links: [] };
  let svg = '', maxY = 0;
  cols.forEach((steps, i) => {
    const r = drawColumn(steps, COLW / 2 + 10 + i * COLW, 14, ctx);
    svg += r.svg; maxY = Math.max(maxY, r.y);
  });
  for (const l of ctx.links) {   // atención cruzada: del encoder al decoder
    const a = ctx.anchors[l.from];
    if (a) svg += `<path class="xlink" d="M${a.x} ${a.y} C${a.x + 40} ${a.y}, ${l.x - 40} ${l.y}, ${l.x - 2} ${l.y}" marker-end="url(#ah-${uid})"/>`;
  }
  const W = cols.length * COLW + 20;
  return `<svg class="arch" viewBox="0 0 ${W} ${maxY + 16}" role="img" aria-label="Diagrama de ${esc(m.name)}">` +
    `<defs><marker id="ah-${uid}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">` +
    `<path d="M0 0L8 4L0 8z" class="ahp"/></marker></defs>${svg}</svg>`;
}

// claves → firma de cada nodo de un modelo (para comparar)
function signatures(m) {
  const map = new Map();
  const walk = steps => steps.forEach(s => { if (s.key) map.set(s.key, sig(s)); if (s.steps) walk(s.steps); });
  columns(m).forEach(walk);
  return map;
}

// ---------- tabla de hiperparámetros ----------
const dec = x => String(x).replace('.', ',');
function rows(m) {
  const p = m.active
    ? `${m.approx ? '~' : ''}${short(m.params)} totales · ${m.approx ? '~' : ''}${short(m.active)} activos por token`
    : `${m.approx ? '~' : ''}${m.approx ? short(m.params) : fmt(m.params)}`;
  return [
    ['Tipo', m.encdec ? 'Encoder-decoder (traductor)' : 'Solo decoder (modelo de lenguaje)'],
    ['Tokens', m.tokens === 'w2v' ? `Palabras de Word2Vec (${fmt(m.vocab)})` : `BPE de bytes (${fmt(m.vocab)})`],
    ['Ventana', `${m.window} ${m.tokens === 'w2v' ? 'palabras' : 'tokens'}`],
    ['d_model', m.d],
    ['Capas', m.encdec ? `${m.layers} encoder + ${m.layers} decoder` : m.layers],
    ['Cabezas', `${m.heads} × ${m.d / m.heads}`],
    ['FFN', m.moe ? `MoE: ${m.moe.experts} expertos SwiGLU de ${m.ff}, top-${m.moe.top}`
      : m.act === 'swiglu' ? `SwiGLU ${m.ff}` : `ReLU ${m.ff} (${dec(+(m.ff / m.d).toFixed(1))}×)`],
    ['Norma', `${normName(m)} ${m.normPos === 'pre' ? 'pre-norm' : 'post-norm'}${m.finalNorm ? ' + final' : ''}`],
    ['Posición', m.pos === 'rope' ? 'RoPE (rota Q y K)' : 'Sinusoidal sumada'],
    ['Embedding', m.table !== m.d ? `Tabla ${m.table} + proyección (cuello de botella)` : `Dimensión completa${m.scale ? ' ×√d' : ''}`],
    ['Salida', m.out === 'tied' ? 'Atada al embedding' : 'Dense propia'],
    ['Dropout', dec(m.dropout)],
    ['Parámetros', p],
    ['Datos', m.data],
    ['Estado', m.status],
  ];
}

// ---------- interfaz ----------
const $ = id => document.getElementById(id);
const byId = id => MODELS.find(m => m.id === id);

function fillSelect(sel, value, allowNone) {
  sel.innerHTML = (allowNone ? '<option value="">— solo uno —</option>' : '') +
    MODELS.map(m => `<option value="${m.id}"${m.id === value ? ' selected' : ''}>${esc(m.name)}</option>`).join('');
}

function card(m, other) {
  let diff = () => false;
  if (other) { const o = signatures(other); diff = (k, s) => o.get(k) !== s; }
  return `<article class="card arch-card${m.encdec ? ' wide' : ''}"><header><b>${esc(m.name)}</b><span class="tag">${esc(m.family)}</span></header>` +
    `<p class="meta">${esc(m.change)} · <a href="${NB}${m.nb}">notebook</a></p>` +
    `<div class="arch-svg">${diagram(m, diff)}</div></article>`;
}

function table(a, b) {
  const ra = rows(a), rb = b ? rows(b) : null;
  const head = `<tr><th></th><th>${esc(a.name)}</th>${b ? `<th>${esc(b.name)}</th>` : ''}</tr>`;
  const body = ra.map(([k, v], i) => {
    const w = rb && rb[i][1];
    const d = rb && String(v) !== String(w) ? ' class="diff"' : '';
    return `<tr${d}><td>${k}</td><td>${esc(v)}</td>${rb ? `<td>${esc(w)}</td>` : ''}</tr>`;
  }).join('');
  return `<table class="arch-table">${head}${body}</table>`;
}

function render() {
  const a = byId($('arch-a').value), b = byId($('arch-b').value) || null;
  const nd = b ? rows(a).filter((r, i) => String(r[1]) !== String(rows(b)[i][1])).length : 0;
  $('arch-summary').textContent = b
    ? (a === b ? 'Es el mismo modelo.' : `${nd} de ${rows(a).length} características distintas; los componentes que cambian van marcados con ≠ y borde punteado.`)
    : 'Elige un segundo modelo para comparar.';
  $('arch-diagrams').className = b ? 'arch-grid two' : 'arch-grid';
  $('arch-diagrams').innerHTML = card(a, b) + (b ? card(b, a) : '');
  $('arch-table').innerHTML = table(a, b);
  if (location.hash.startsWith('#arquitecturas')) history.replaceState(null, '', `#arquitecturas?a=${a.id}${b ? `&b=${b.id}` : ''}`);
}

function init() {
  const q = new URLSearchParams(location.hash.split('?')[1] || '');
  fillSelect($('arch-a'), byId(q.get('a')) ? q.get('a') : 'biscay_v3', false);
  fillSelect($('arch-b'), q.has('b') ? (byId(q.get('b')) ? q.get('b') : '') : 'schiphol_v2', true);
  $('arch-a').addEventListener('change', render);
  $('arch-b').addEventListener('change', render);
  $('arch-swap').addEventListener('click', () => {
    const a = $('arch-a').value, b = $('arch-b').value;
    if (!b) return;
    $('arch-a').value = b; $('arch-b').value = a; render();
  });
  $('arch-legend').innerHTML = [['emb', 'embedding / salida'], ['pe', 'posición'], ['ln', 'LayerNorm'], ['rms', 'RMSNorm'],
    ['attn', 'atención'], ['ffn', 'FFN ReLU'], ['glu', 'SwiGLU'], ['moe', 'MoE']]
    .map(([k, t]) => `<span class="k-${k}">${t}</span>`).join('');
  render();
}

init();
