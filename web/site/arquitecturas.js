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
    data: 'en→es: Europarl, News Commentary y ONU (4,5M pares)', status: 'entrenando',
    change: 'Traductor: réplica literal del Transformer Base de Attention Is All You Need. Encoder y decoder de 6 capas post-norm, atención cruzada en el decoder, un embedding compartido ×√d atado a la salida, label smoothing 0,1 y beam search de 4.' },
];

// Un modelo que es literalmente otro más un cambio: su bloque se dibuja como "bloque de <base>".
const BASE = { biscay_v2: 'biscay', biscay_es: 'biscay', florianopolis_v5_es: 'florianopolis_v5',
  schiphol_v2: 'biscay_v3', schiphol_v3: 'biscay_v3' };
const BENCH_ID = { santiago_v5: 'mini_23_v3' };   // id del modelo en benchmarks.json, si difiere
// Word2Vec v4 es un modelo propio, pre-entrenado aparte: Santiago, Andes y Ezeiza lo llevan adentro como embedding.
const W2V = { name: 'Word2Vec v4', href: 'https://github.com/eanorambuena/learning-ai/blob/main/notebooks/myWord2Vec/v4/15_v4_word2vec_largevocab.ipynb' };

// paper de cada componente (tooltip y leyenda)
const REF = {
  emb: ['Press & Wolf 2017 (salida atada)', 'https://arxiv.org/abs/1608.05859'],
  pe: ['Vaswani et al. 2017 §3.5', 'https://arxiv.org/abs/1706.03762'],
  ln: ['Ba et al. 2016 · Xiong et al. 2020 (pre-norm)', 'https://arxiv.org/abs/2002.04745'],
  rms: ['Zhang & Sennrich 2019', 'https://arxiv.org/abs/1910.07467'],
  attn: ['Vaswani et al. 2017 §3.2 · RoPE: Su et al. 2021', 'https://arxiv.org/abs/1706.03762'],
  ffn: ['Vaswani et al. 2017 §3.3', 'https://arxiv.org/abs/1706.03762'],
  glu: ['Shazeer 2020', 'https://arxiv.org/abs/2002.05202'],
  moe: ['Fedus et al. 2021 (Switch) · Zoph et al. 2022', 'https://arxiv.org/abs/2101.03961'],
  w2v: ['Mikolov et al. 2013', 'https://arxiv.org/abs/1301.3781'],
};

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
  w2v: 'Modelo Word2Vec propio (skip-gram con muestreo negativo), entrenado antes y por separado. Sus vectores inicializan la tabla de embedding, que después se sigue entrenando.',
};
const tip = k => KIND[k] + (REF[k] ? ` — ${REF[k][0]}` : '');

// ---------- pasos del diagrama ----------
// Cada nodo lleva una clave estable (para emparejarlo al comparar) y su texto visible (si difiere, se marca).
const box = (key, kind, label, sub = '', extra = {}) => ({ t: 'box', key, kind, label, sub, ...extra });
const fmt = n => n.toLocaleString('es-CL');
const short = n => n >= 1e6 ? `${(n / 1e6).toFixed(n >= 1e8 ? 0 : 1).replace('.', ',').replace(/,0$/, '')}M` : `${Math.round(n / 1e3)}K`;
const normName = m => m.norm === 'rms' ? 'RMSNorm' : 'LayerNorm';

let DETAIL = false;   // "ver dentro de la atención"

function attnBox(m, key = 'attn', label = 'Atención causal', { mask = true, cross = false } = {}) {
  const hd = m.d / m.heads;
  const sub = `Q K V O ${m.encdec ? 'con' : 'sin'} sesgo${m.pos === 'rope' ? ' · RoPE en Q y K' : ''}`;
  return box(key, 'attn', `${label} · ${m.heads}×${hd}`, sub,
    { ...(m.pos === 'rope' ? { pill: 'RoPE' } : {}), ...(DETAIL ? { t: 'attnx', mask, cross, rope: m.pos === 'rope', hd } : {}) });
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
    s.push(box(p + 'emb', 'emb', `Embedding ${vocab}×${m.table}`, m.tokens === 'w2v' ? 'vectores de Word2Vec, entrenable' : 'tabla chica',
      m.tokens === 'w2v' ? { capsule: W2V } : {}));
    s.push(box(p + 'proj', 'emb', `Proyección ${m.table}→${m.d}`, 'cuello de botella'));
  } else {
    const parts = [m.tokens === 'w2v' ? 'Word2Vec entrenable' : '', m.scale ? '×√d' : '', m.encdec ? 'compartido en/es' : ''].filter(Boolean);
    s.push(box(p + 'emb', 'emb', `Embedding ${vocab}×${m.d}`, parts.join(' · '), m.tokens === 'w2v' ? { capsule: W2V } : {}));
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

// Si el modelo hereda el bloque de otro, devuelve { name, swapped: claves de los nodos que cambió }.
function inherited(m) {
  const b = BASE[m.id] && byId(BASE[m.id]);
  if (!b) return null;
  const mine = new Map(), theirs = new Map();
  const walk = (steps, map) => steps.forEach(s => { if (s.key) map.set(s.key, sig(s)); });
  walk(blockSteps(m), mine); walk(blockSteps(b), theirs);
  return { name: b.name, swapped: [...mine].filter(([k, v]) => theirs.get(k) !== v).map(([k]) => k) };
}

function columns(m) {
  if (!m.encdec) {
    return [[
      box('in', 'io', m.tokens === 'w2v' ? 'Palabras' : 'Tokens BPE', `vocab ${fmt(m.vocab)} · ventana ${m.window}`),
      ...embedSteps(m),
      { t: 'block', key: 'block', n: m.layers, steps: blockSteps(m), base: inherited(m) },
      ...outSteps(m),
    ]];
  }
  const enc = [
    box('enc.in', 'io', 'Oración en inglés', `BPE conjunto ${short(m.vocab)} · ≤ ${m.window}`),
    ...embedSteps(m, 'enc.'),
    { t: 'block', key: 'enc.block', title: 'Encoder', n: m.layers, steps: blockSteps(m, { attn: attnBox(m, 'enc.attn', 'Atención', { mask: false }) }), anchor: 'enc' },
  ].map(s => s.t === 'block' ? { ...s, steps: s.steps.map(x => x.key ? { ...x, key: x.key.startsWith('enc.') ? x.key : 'enc.' + x.key } : x) } : s);
  const dec = [
    box('in', 'io', 'Traducción hasta t', 'desplazada un token'),
    ...embedSteps(m),
    { t: 'block', key: 'block', title: 'Decoder', n: m.layers,
      steps: blockSteps(m, { cross: { ...attnBox(m, 'cross', 'Atención cruzada', { mask: false, cross: true }), target: 'enc' } }) },
    ...outSteps(m),
  ];
  return [enc, dec];
}

// ---------- dibujo ----------
const BW = 236, BH = 40, GAP = 16, PAD = 14, COLW = BW + 2 * PAD + 40;
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const sig = s => JSON.stringify([s.label, s.sub, s.foot, s.pill, s.n, s.title]);

function nodeHeight(s) {
  if (s.capsule) return BH + 30;
  return s.t === 'moe' ? 114 : s.t === 'glu' ? 78 : s.t === 'attnx' ? 132 : s.t === 'add' ? 18 : s.t === 'res' ? 0 : BH;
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
      const inner = drawColumn(s.steps, cx, top + 30, { ...ctx, swapped: s.base ? s.base.swapped : [] });
      const h = inner.y + PAD - top;
      const d = ctx.diff(s.key, sig(s)) ? ' diff' : '';
      const from = s.base ? (s.base.swapped.length ? `bloque de ${s.base.name} · ` : `= bloque de ${s.base.name} · `) : '';
      svg += `<g class="block${d}${s.base ? ' inh' : ''}"><title>Se repite ${s.n} veces: la salida de una capa es la entrada de la siguiente.${s.base ? ` Es el bloque de ${s.base.name}${s.base.swapped.length ? ' con un componente cambiado (marcado "nuevo")' : ', sin cambios'}.` : ''}</title>` +
        `<rect x="${cx - BW / 2 - PAD - 18}" y="${top}" width="${BW + 2 * PAD + 36}" height="${h}" rx="12"/>` +
        `<text class="bt" x="${cx - BW / 2 - PAD - 8}" y="${top + 19}">${esc(s.title ? s.title + ' · ' : '')}${esc(from)}${from ? '×' : 'bloque ×'} ${s.n}</text></g>` +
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
    let top = y + (prevBottom === null ? 0 : GAP);
    arrow(top);
    let h = nodeHeight(s);
    const x = cx - BW / 2;
    if (s.capsule) {   // un modelo propio entrenado aparte, metido como pieza de este
      svg += `<g class="capsule k-w2v"><title>${esc(tip('w2v'))}</title><a href="${s.capsule.href}">` +
        `<rect x="${x - 8}" y="${top}" width="${BW + 16}" height="${h}" rx="10"/>` +
        `<text class="ct" x="${x}" y="${top + 15}">modelo ${esc(s.capsule.name)} · pre-entrenado aparte ↗</text></a></g>`;
      top += 22; h = BH;
    }
    const d = ctx.diff(s.key, sig(s));
    const isNew = ctx.swapped && ctx.swapped.includes(s.key);
    svg += `<g class="node k-${s.kind}${d ? ' diff' : ''}"><title>${esc(tip(s.kind))}</title>` +
      `<rect class="nb" x="${x}" y="${top}" width="${BW}" height="${h}" rx="7"/>` +
      (d ? `<text class="neq" x="${x - 8}" y="${top + 17}" text-anchor="end">≠</text>` : '') +
      `<text class="lb" x="${cx}" y="${top + 17}" text-anchor="middle">${esc(s.label)}</text>` +
      (s.sub ? `<text class="sb" x="${cx}" y="${top + 32}" text-anchor="middle">${esc(s.sub)}</text>` : '');
    if (isNew) svg += `<g class="pill new"><rect x="${x + 4}" y="${top - 8}" width="44" height="16" rx="8"/>` +
      `<text x="${x + 26}" y="${top + 4}" text-anchor="middle">nuevo</text></g>`;
    if (s.pill) svg += `<g class="pill"><rect x="${x + BW - 44}" y="${top - 8}" width="40" height="16" rx="8"/>` +
      `<text x="${x + BW - 24}" y="${top + 4}" text-anchor="middle">${esc(s.pill)}</text></g>`;
    if (s.t === 'glu') svg += gluInner(cx, top + 40);
    if (s.t === 'attnx') svg += attnInner(s, cx, top + 40);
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

// atención por dentro (Vaswani et al. 2017 §3.2): proyecciones, producto punto escalado, máscara, softmax y mezcla de V
function attnInner(s, cx, y) {
  const mini = (x, w, t, cls = 'mini') => `<rect class="${cls}" x="${x}" y="${y}" width="${w}" height="20" rx="4"/>` +
    `<text class="mt" x="${x + w / 2}" y="${y + 14}" text-anchor="middle">${t}</text>`;
  const x0 = cx - (BW - 20) / 2, w3 = (BW - 20 - 12) / 3;
  const src = s.cross ? ['W_Q·x', 'W_K·enc', 'W_V·enc'] : ['W_Q·x', 'W_K·x', 'W_V·x'];
  let g = '';
  src.forEach((t, i) => { g += mini(x0 + i * (w3 + 6), w3, t + (s.rope && i < 2 ? ' ⟲' : '')); });
  const row = (dy, t) => { y += dy; g += mini(x0, BW - 20, t); };
  row(24, `QKᵀ / √${s.hd}${s.mask ? ' + máscara causal' : ''}`);
  row(24, 'softmax por fila → pesos');
  row(24, `pesos · V, por cabeza → concat → W_O`);
  if (s.rope) g += `<text class="sb" x="${cx}" y="${y + 34}" text-anchor="middle">⟲ = rotación RoPE según la posición</text>`;
  return g;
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

// ---------- dónde están los parámetros ----------
// Cuenta exacta según el código de los notebooks (atención sin sesgo salvo Vero; FFN ReLU con sesgo; SwiGLU sin sesgo;
// salida atada con sesgo). Coincide con model.count_params() de cada notebook: lo comprueba check() abajo.
function paramParts(m) {
  const { d, ff, layers: L } = m, V = m.vocab;
  const norm = m.norm === 'rms' ? d : 2 * d;
  const attn = 4 * d * d + (m.encdec ? 4 * d : 0);
  const ffn1 = m.act === 'swiglu' ? 3 * d * ff : 2 * d * ff + ff + d;
  const E = m.moe ? m.moe.experts : 1;
  const parts = { emb: V * m.table + (m.table !== d ? m.table * d + d : 0), attn: 0, norm: 0, ffn: 0, router: 0,
    out: m.out === 'tied' ? V + (m.table !== d ? d * m.table : 0) : d * V + V };
  if (m.encdec) {
    parts.attn = L * attn * 3; parts.norm = L * norm * 5; parts.ffn = L * ffn1 * 2;
  } else {
    parts.attn = L * attn; parts.norm = L * 2 * norm + (m.finalNorm ? norm : 0);
    parts.ffn = L * ffn1 * E; parts.router = m.moe ? L * d * E : 0;
  }
  const total = Object.values(parts).reduce((a, b) => a + b, 0);
  return { parts, total, active: total - (E - 1) * L * ffn1 };
}

const PART = [['emb', 'emb', 'embedding'], ['attn', 'attn', 'atención'], ['norm', 'ln', 'normas'],
  ['ffn', 'ffn', 'FFN'], ['router', 'moe', 'router'], ['out', 'out', 'salida']];

function paramBar(m) {
  const { parts, total, active } = paramParts(m);
  const ffnKind = m.moe ? 'moe' : m.act === 'swiglu' ? 'glu' : 'ffn';
  const seg = PART.filter(([k]) => parts[k]).map(([k, kind, name]) => {
    kind = k === 'ffn' ? ffnKind : k === 'norm' ? m.norm : kind;
    const pct = parts[k] / total * 100;
    const label = k === 'ffn' && m.moe ? `${m.moe.experts} expertos` : name;
    return { k, kind, pct, label, n: parts[k] };
  });
  const bar = seg.map(x => `<span class="k-${x.kind}" style="width:${x.pct}%" title="${x.label}: ${fmt(x.n)} (${x.pct.toFixed(1).replace('.', ',')} %)"></span>`).join('');
  const leg = seg.filter(x => x.pct >= 1).map(x => `<span class="k-${x.kind}">${x.label} ${Math.round(x.pct)} %</span>`).join('');
  const act = m.moe ? ` · <b>${short(active)}</b> activos por token (${Math.round(active / total * 100)} %): el router usa 1 experto de ${m.moe.experts}` : '';
  return `<div class="pbar-wrap"><div class="meta">Dónde están los ${m.approx ? '~' : ''}${short(total)} parámetros${act}</div>` +
    `<div class="pbar">${bar}</div><div class="legend small">${leg}</div></div>`;
}

// ---------- forma: ancho contra profundidad ----------
// Misma escala para todos los modelos: el ancho del rectángulo es d_model y el alto, el número de capas.
const depth = m => m.encdec ? m.layers * 2 : m.layers;
const SX = 200 / 768, SY = 9;

function shapeGlyph(m) {
  const w = m.d * SX, L = depth(m), h = L * SY, W = 220, H = 12 * SY + 4;
  let g = '';
  for (let i = 0; i < L; i++) g += `<rect class="layer${m.encdec && i < m.layers ? ' enc' : ''}" x="${(W - w) / 2}" y="${H - (i + 1) * SY}" width="${w}" height="${SY - 2}" rx="1.5"/>`;
  return `<div class="shape"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Forma: ancho ${m.d}, ${L} capas">${g}</svg>` +
    `<span class="meta">forma · ancho ${m.d} × ${L} capas${m.encdec ? ' (6 encoder + 6 decoder)' : ''} · d/L = ${Math.round(m.d / L)}</span></div>`;
}

// mapa de todos los modelos: cada rayo desde el origen es una proporción d/L fija
function shapeMap(a, b) {
  const W = 600, H = 240, l = 40, r = 60, t = 12, bo = 34;
  const x = d => l + d / 800 * (W - l - r), y = L => H - bo - L / 13 * (H - t - bo);
  const groups = new Map();
  for (const m of MODELS) {
    const k = `${m.d}x${depth(m)}`;
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(m);
  }
  let g = '';
  for (const q of [16, 32, 64, 128]) {   // rayos de proporción constante
    const L = Math.min(13, 800 / q), d = L * q;
    g += `<line class="ray" x1="${x(0)}" y1="${y(0)}" x2="${x(d)}" y2="${y(L)}"/><text class="sb" x="${x(d) + 3}" y="${y(L) + (L >= 13 ? 10 : -3)}">d/L=${q}</text>`;
  }
  for (const v of [0, 200, 400, 600, 800]) g += `<text class="sb" x="${x(v)}" y="${H - bo + 14}" text-anchor="middle">${v}</text>`;
  for (const v of [0, 4, 8, 12]) g += `<text class="sb" x="${l - 6}" y="${y(v) + 3}" text-anchor="end">${v}</text>`;
  g += `<text class="sb" x="${(W + l) / 2}" y="${H - 4}" text-anchor="middle">ancho d_model →</text>` +
    `<text class="sb" transform="translate(11 ${(H - bo) / 2}) rotate(-90)" text-anchor="middle">capas →</text>`;
  const placed = [];   // etiquetas ya puestas, para no encimarlas
  const free = (x1, x2, ly) => !placed.some(p => Math.abs(p.y - ly) < 11 && x1 < p.x2 && x2 > p.x1);
  for (const ms of [...groups.values()].sort((p, q) => p[0].d - q[0].d)) {
    const m = ms[0], hot = ms.includes(a) ? 'a' : ms.includes(b) ? 'b' : '';
    const fams = [...new Set(ms.map(z => z.family))].join(', ');
    const label = fams + (ms.length > 1 ? ` (${ms.length})` : ''), px = x(m.d), py = y(depth(m));
    let ly = py + 4;
    const lw = label.length * (hot ? 7 : 6) + 6;
    while (!free(px + 8, px + 8 + lw, ly)) ly += 12;
    placed.push({ x1: px + 8, x2: px + 8 + lw, y: ly });
    g += `<g class="pt ${hot}"><title>${esc(ms.map(z => z.name).join(', '))}: ancho ${m.d}, ${depth(m)} capas</title>` +
      `<circle cx="${x(m.d)}" cy="${y(depth(m))}" r="${hot ? 6 : 4}"/>` +
      (ly !== py + 4 ? `<line class="lead" x1="${px + 3}" y1="${py + 3}" x2="${px + 7}" y2="${ly - 3}"/>` : '') +
      `<text x="${px + 8}" y="${ly}">${esc(label)}</text></g>`;
  }
  return `<svg class="arch shapemap" viewBox="0 0 ${W} ${H}" role="img" aria-label="Ancho contra profundidad de todos los modelos">${g}</svg>`;
}

// ---------- resultados (benchmarks.json) ----------
let BENCH = {};
const METRICS = [   // [clave, nombre, menor es mejor, formato]
  ['test_bpb', 'bits/byte WikiText', true, x => x.toFixed(3)],
  ['fineweb_bpb', 'bits/byte FineWeb', true, x => x.toFixed(3)],
  ['test_word_ppl', 'perplejidad por palabra', true, x => x.toFixed(0)],
  ['test_acc', 'acierto siguiente token', false, x => (x * 100).toFixed(1) + ' %'],
  ['lambada_acc', 'LAMBADA', false, x => (x * 100).toFixed(1) + ' %'],
  ['blimp', 'BLiMP (gramática)', false, x => (x * 100).toFixed(1) + ' %'],
  ['commonsense', 'sentido común (4 tests)', false, x => (x * 100).toFixed(1) + ' %'],
];
const benchOf = m => BENCH[BENCH_ID[m.id] || m.id];

function results(a, b) {
  const ra = benchOf(a), rb = b && benchOf(b);
  if (!ra && !rb) return '<p class="meta">Sin resultados de benchmark todavía.</p>';
  const ms = METRICS.filter(([k]) => (ra && ra[k] != null) || (rb && rb[k] != null));
  const cell = (r, o, [k, , low, f]) => {
    if (!r || r[k] == null) return '<td>—</td>';
    const win = o && o[k] != null && r[k] !== o[k] && (low ? r[k] < o[k] : r[k] > o[k]);
    return `<td${win ? ' class="win"' : ''}>${f(r[k])}</td>`;
  };
  const head = `<tr><th></th><th>${esc(a.name)}</th>${b ? `<th>${esc(b.name)}</th>` : ''}</tr>`;
  return `<table class="arch-table">${head}${ms.map(m => `<tr><td>${m[1]}${m[2] ? ' ↓' : ' ↑'}</td>${cell(ra, rb, m)}${b ? cell(rb, ra, m) : ''}</tr>`).join('')}</table>` +
    `<p class="meta">↓ menor es mejor · ↑ mayor es mejor · en negrita, el mejor de los dos. Mismo conjunto de test para todos (ver pestaña Lenguaje).</p>`;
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
    (BASE[m.id] && !inherited(m).swapped.length ? `<p class="meta"><b>Arquitectura idéntica a ${esc(byId(BASE[m.id]).name)}</b>: lo que cambia es el entrenamiento o los datos.</p>` : '') +
    shapeGlyph(m) + `<div class="arch-svg">${diagram(m, diff)}</div>${paramBar(m)}</article>`;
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
  $('arch-results').innerHTML = results(a, b);
  $('arch-shape').innerHTML = shapeMap(a, b);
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
    ['attn', 'atención'], ['ffn', 'FFN ReLU'], ['glu', 'SwiGLU'], ['moe', 'MoE'], ['w2v', 'modelo dentro del modelo']]
    .map(([k, t]) => `<a class="k-${k}" href="${REF[k][1]}" title="${esc(tip(k))}">${t}</a>`).join('');
  $('arch-detail').addEventListener('change', e => { DETAIL = e.target.checked; render(); });
  render();
  fetch('benchmarks.json').then(r => r.json()).then(d => {
    BENCH = Object.fromEntries(d.models.map(m => [m.id, m])); render();
  }).catch(() => {});
}

// el catálogo debe dar exactamente los parámetros que reporta cada notebook
export function check() {
  return MODELS.filter(m => !m.approx).map(m => {
    const p = paramParts(m);
    return [m.id, p.total === m.params && (!m.active || p.active === m.active), p.total, m.params, p.active, m.active];
  });
}

if (typeof document !== 'undefined') init();
