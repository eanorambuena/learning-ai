// Explorador de arquitecturas: un catálogo de los modelos, con los datos sacados de las celdas de hiperparámetros y del
// modelo de cada notebook, y un diagrama SVG por modelo generado desde ese catálogo. Así cada diagrama refleja lo que
// cambia de verdad (post/pre-norm, LayerNorm/RMSNorm, sinusoidal/RoPE, ReLU/SwiGLU/MoE, bottleneck, weight tying), con
// el ancho a escala, y al comparar dos modelos se alinean fila a fila y se marcan los componentes distintos.

const NB = 'https://github.com/eanorambuena/learning-ai/blob/main/notebooks/nlp/';
const W2V_VOCAB = 9204;   // palabras de Word2Vec v4 (Ezeiza le suma <unk>)
const BPE_VOCAB = 8192;

// ---------- catálogo ----------
// norm: 'ln' | 'rms'; normPos: 'post' | 'pre'; pos: 'sin' | 'rope'; act: 'relu' | 'swiglu'; out: 'dense' | 'tied'
// table: dimensión de la tabla de embedding (128 con projection a d = bottleneck; d = completa)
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
    change: 'Mini Transformer post-norm, como el paper original (la norm va después de cada suma residual). Usa embeddings de Word2Vec y un output Dense con pesos propios.' },
  { id: 'andes_v4', name: 'Andes v4', family: 'Andes', nb: '24_v4_andes2.8Mparams_20Mchars_mixedFP16.ipynb',
    tokens: 'w2v', vocab: W2V_VOCAB, window: 32, d: 128, table: 128, layers: 4, heads: 4, ff: 128, act: 'relu',
    norm: 'ln', normPos: 'pre', pos: 'sin', out: 'dense', dropout: 0.2, params: 2761716,
    data: 'WikiText-103 (20M caracteres)', status: 'entrenado',
    change: 'Pasa a pre-norm (la norm antes de la attention y de la FFN, sin tocar el camino residual) y a 4 layers: entrena más estable.' },
  { id: 'ezeiza_v4', name: 'Ezeiza v4', family: 'Ezeiza', nb: '26_v4_ezeiza6Mparams_200Mchars.ipynb',
    tokens: 'w2v', vocab: W2V_VOCAB + 1, window: 256, d: 320, table: 128, layers: 6, heads: 8, ff: 640, act: 'relu',
    norm: 'ln', normPos: 'pre', pos: 'sin', out: 'tied', dropout: 0.2, params: 6198325,
    data: 'WikiText-103 (200M caracteres)', status: 'entrenado',
    change: 'Más ancho (d_model 320) y más profundo (6 layers). Una projection lleva Word2Vec de 128 a 320 (bottleneck) y el output usa weight tying con el embedding, con un token <unk> nuevo.' },
  { ...flor, id: 'florianopolis', name: 'Florianópolis v1', nb: '27_florianopolis6Mparams_200Mchars.ipynb',
    d: 320, table: 128, layers: 6, ff: 640, dropout: 0.2, params: 6067648, data: 'WikiText-103 (200M caracteres)', status: 'entrenado',
    change: 'Cambia las palabras por byte-level BPE (8192 tokens): ya no existe <unk>. Mantiene la tabla de 128 con projection (bottleneck).' },
  { ...flor, id: 'florianopolis_v2', name: 'Florianópolis v2', nb: '27_v2_florianopolis9Mparams_200Mchars.ipynb',
    d: 448, table: 128, layers: 6, ff: 1344, dropout: 0.1, params: 13235648, data: 'WikiText-103 (200M caracteres)', status: 'entrenado',
    change: 'Más ancho: d_model 448 y FFN de 1344 (3×).' },
  { ...flor, id: 'florianopolis_v3', name: 'Florianópolis v3', nb: '27_v3_florianopolis9Mparams_400Mchars.ipynb',
    d: 360, table: 128, layers: 6, ff: 1080, dropout: 0.1, params: 8942568, data: 'WikiText-103 (400M caracteres)', status: 'entrenado',
    change: 'd_model 360 y el doble de datos.' },
  { ...flor, id: 'florianopolis_v4', name: 'Florianópolis v4', nb: '27_v4_florianopolis11Mparams_518Mchars.ipynb',
    d: 360, table: 360, scale: true, finalNorm: true, layers: 6, ff: 1080, dropout: 0, params: 10751312,
    data: 'WikiText-103 completo (518M caracteres)', status: 'entrenado',
    change: 'Quita el bottleneck de 128: la tabla pasa a d_model completo y se escala ×√d. Agrega LayerNorm final, saca el dropout y entrena con AdamW y warmup.' },
  { ...flor, id: 'florianopolis_v5', name: 'Florianópolis v5', nb: '27_v5_florianopolis20Mparams_518Mchars.ipynb',
    d: 448, table: 448, scale: true, finalNorm: true, layers: 8, ff: 1344, dropout: 0, params: 19764096,
    data: 'WikiText-103 completo (518M caracteres)', status: 'entrenado',
    change: '8 layers y d_model 448 (~20M parámetros), entrenado en bf16.' },
  { ...flor, id: 'florianopolis_v5_es', name: 'Florianópolis v5-ES', nb: '32_florianopolis_v5_es_20Mparams.ipynb',
    d: 448, table: 448, scale: true, finalNorm: true, layers: 8, ff: 1344, dropout: 0, params: 19764096,
    data: 'Wikipedia en español', status: 'entrenado',
    change: 'Florianópolis v5 entrenado en español, con su propio tokenizer BPE.' },
  { ...biscay, id: 'biscay', name: 'Biscay v1', nb: '30_biscay38Mparams_wiki_fineweb.ipynb', params: 38061312,
    data: 'WikiText-103 + FineWeb-Edu (1,7B caracteres)', status: 'entrenado',
    change: 'Escala a d_model 640 (10 heads de 64) y suma texto educativo de FineWeb-Edu.' },
  { ...biscay, id: 'biscay_v2', name: 'Biscay v2', nb: '31_biscay_v2_38Mparams_annealing.ipynb', params: 38061312,
    data: 'WikiText-103 + FineWeb-Edu (2,9B caracteres), annealing 70% Wiki', status: 'entrenado',
    change: 'Misma arquitectura que v1: cambia solo el entrenamiento (1 epoch con annealing, terminando con WikiText).' },
  { ...biscay, id: 'biscay_es', name: 'Biscay-ES', nb: '33_biscay_es_38Mparams.ipynb', params: 38061312,
    data: 'Wikipedia en español', status: 'entrenado', change: 'Biscay v1 en español.' },
  { ...biscay, id: 'schiphol', name: 'Schiphol v1', family: 'Schiphol', nb: '34_schiphol63Mparams.ipynb',
    d: 768, table: 768, heads: 12, ff: 3072, params: 62979584, data: 'WikiText-103 + FineWeb-Edu', status: 'detenido',
    change: 'd_model 768 y FFN 4× como el Transformer Base (~63M). Se detuvo porque la loss se estancó en ~6,0: learning rate y warmup demasiado agresivos para ese ancho.' },
  { ...biscay3, id: 'biscay_v3', name: 'Biscay v3', nb: '35_biscay_v3_38Mparams_rope_rmsnorm_swiglu.ipynb', params: 38029952,
    data: 'igual que Biscay v2', status: 'entrenado',
    change: 'Moderniza el block con los mismos parámetros que v2: RoPE (la posición entra rotando Q y K dentro de la attention) en vez del positional encoding sinusoidal sumado, RMSNorm en vez de LayerNorm y SwiGLU en vez de ReLU.' },
  { ...biscay3, id: 'schiphol_v2', name: 'Schiphol v2', family: 'Schiphol', nb: '37_schiphol_v2_38Mparams_moe.ipynb',
    moe: { ...MOE, experts: 8 }, params: 175696512, active: 38070912, data: 'igual que Biscay v2', status: 'entrenado',
    change: 'Biscay v3 idéntico, salvo que la FFN de cada layer es un Mixture of Experts: 8 experts SwiGLU, cada uno igual a la FFN de Biscay v3, y un router que manda cada token a uno solo (top-1). Tiene ~176M parámetros totales, pero el cómputo por token es el de Biscay v3 (~38M activos).' },
  { ...biscay3, id: 'schiphol_v3', name: 'Schiphol v3', family: 'Schiphol', nb: '38_schiphol_v3_moe.ipynb',
    moe: { ...MOE, experts: 12 }, params: 254e6, active: 38e6, approx: true, data: 'igual que Biscay v2', status: 'sin resultados aún',
    change: 'Schiphol v2 con 12 experts por layer: ~254M parámetros totales y el mismo cómputo por token (~38M activos).' },
  { id: 'vero_v0', name: 'Vero v0', family: 'Vero', nb: '36_vero_v0_attention_is_all_you_need.ipynb', encdec: true,
    tokens: 'bpe', vocab: 37000, window: 128, d: 512, table: 512, scale: true, layers: 6, heads: 8, ff: 2048, act: 'relu',
    norm: 'ln', normPos: 'post', pos: 'sin', out: 'tied', dropout: 0.1, params: 63e6, approx: true,
    data: 'en→es: Europarl, News Commentary y ONU (4,5M pares)', status: 'entrenando',
    change: 'Traductor: réplica literal del Transformer Base de Attention Is All You Need. Encoder y decoder de 6 layers post-norm, cross-attention en el decoder, un embedding compartido ×√d con weight tying al output, label smoothing 0,1, teacher forcing y beam search 4.' },
];

// Un modelo que es literalmente otro más un cambio: su bloque se dibuja como "bloque de <base>".
const BASE = { biscay_v2: 'biscay', biscay_es: 'biscay', florianopolis_v5_es: 'florianopolis_v5',
  schiphol_v2: 'biscay_v3', schiphol_v3: 'biscay_v3' };
const BENCH_ID = { santiago_v5: 'mini_23_v3' };   // id del modelo en benchmarks.json, si difiere
// Word2Vec v4 es un modelo propio, pre-entrenado aparte: Santiago, Andes y Ezeiza lo llevan adentro como embedding.
const W2V = { name: 'Word2Vec v4', href: 'https://github.com/eanorambuena/learning-ai/blob/main/notebooks/myWord2Vec/v4/15_v4_word2vec_largevocab.ipynb' };

// paper de cada componente (tooltip y leyenda)
const REF = {
  emb: ['Press & Wolf 2017 (weight tying)', 'https://arxiv.org/abs/1608.05859'],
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
// Los términos técnicos van en su idioma original (attention, heads, weight tying…); la prosa, en español.
const KIND = {
  io: 'Entrada o salida del modelo (no está a escala: son ids de tokens o probabilidades).',
  emb: 'Embedding: un vector aprendido por token. El ancho de la caja es la dimensión del vector.',
  pe: 'Positional encoding: la attention por sí sola no ve el orden de los tokens.',
  ln: 'LayerNorm (Ba et al. 2016): resta la media y divide por la desviación de cada vector, con scale y bias aprendidos.',
  rms: 'RMSNorm (Zhang & Sennrich 2019): solo divide por la raíz de la media de los cuadrados, sin restar la media ni bias. Más simple y barata que LayerNorm.',
  attn: 'Multi-head attention: cada token mira a los anteriores (causal mask) y mezcla su información. Las franjas son las heads: cada una trabaja en d_model/heads dimensiones.',
  ffn: 'FFN: dos capas Dense con ReLU en medio, aplicadas a cada token por separado. El hexágono se abre de d_model a ff (la capa oculta) y vuelve.',
  glu: 'SwiGLU (Shazeer 2020): W₂(SiLU(W₁x) ⊙ W₃x). Un gate multiplicativo; con 2/3 del ancho oculto tiene los mismos parámetros que la FFN ReLU.',
  moe: 'Mixture of Experts (Switch Transformer, Fedus et al. 2021): un router elige 1 de E experts por token. Cada expert es una FFN completa, así que la capa es E veces más ancha, pero cada token usa una sola.',
  out: 'Output layer: un logit por token del vocabulario.',
  w2v: 'Modelo Word2Vec propio (skip-gram con negative sampling), pre-trained aparte. Sus vectores inicializan la tabla de embedding, que después se sigue entrenando (fine-tuning).',
};
const tip = k => KIND[k] + (REF[k] ? ` — ${REF[k][0]}` : '');

// ---------- pasos del diagrama ----------
// Cada nodo lleva una clave estable (para emparejarlo al comparar), su texto visible (si difiere, se marca) y su ancho
// en dimensiones: w (entrada/salida), wm (ancho del medio: ff en la FFN) o w2 (salida de una proyección).
const box = (key, kind, label, sub = '', extra = {}) => ({ t: 'box', key, kind, label, sub, ...extra });
const fmt = n => n.toLocaleString('es-CL');
const short = n => n >= 1e6 ? `${(n / 1e6).toFixed(n >= 1e8 ? 0 : 1).replace('.', ',').replace(/,0$/, '')}M` : `${Math.round(n / 1e3)}K`;
const dec = x => String(x).replace('.', ',');
const normName = m => m.norm === 'rms' ? 'RMSNorm' : 'LayerNorm';

let DETAIL = false;   // "detalle de la attention"

function attnBox(m, key = 'attn', label = 'Causal self-attention', { mask = true, cross = false } = {}) {
  const hd = m.d / m.heads;
  const sub = `Q K V O ${m.encdec ? 'con' : 'sin'} bias${m.pos === 'rope' ? ' · RoPE en Q y K' : ''}`;
  return box(key, 'attn', `${label} · ${m.heads} heads × ${hd}`, sub,
    { w: m.d, heads: m.heads, ...(DETAIL ? { t: 'attnx', mask, cross, rope: m.pos === 'rope', hd } : {}) });
}

function ffnStep(m) {
  if (m.moe) return { t: 'moe', key: 'ffn', kind: 'moe', m, w: m.d, wm: m.ff,
    label: `MoE · ${m.moe.experts} experts SwiGLU · top-${m.moe.top}`,
    sub: `cada expert ${m.d}→${m.ff}→${m.d} · hidden ${m.moe.experts} × ${m.ff} = ${fmt(m.moe.experts * m.ff)}, activo ${fmt(m.moe.top * m.ff)} por token`,
    foot: `capacity factor ${dec(m.moe.cap)} · load-balancing loss ${dec(m.moe.aux)} · router z-loss 1e-3` };
  if (m.act === 'swiglu') return { t: 'hex', key: 'ffn', kind: 'glu', w: m.d, wm: m.ff,
    label: `SwiGLU · ${m.d}→${m.ff}→${m.d}`, sub: 'W₂(SiLU(W₁x) ⊙ W₃x) · sin bias' };
  return { t: 'hex', key: 'ffn', kind: 'ffn', w: m.d, wm: m.ff, label: `FFN ReLU · ${m.d}→${m.ff}→${m.d}`,
    sub: m.dropout ? `dropout ${dec(m.dropout)}` : 'sin dropout' };
}

function blockSteps(m, { attn = attnBox(m), cross = null } = {}) {
  // las claves salen de la subcapa (attn, cross, ffn): al comparar pre-norm con post-norm, la norm queda en otra fila
  const n = k => box('n.' + k, m.norm, `${normName(m)} · ${m.normPos}-norm`, '', { w: m.d });
  const sub = [attn];
  if (cross) sub.push(cross);
  sub.push(ffnStep(m));
  const out = [];
  sub.forEach(s => {
    const k = s.key.replace('enc.', ''), res = { t: 'res', key: 'r.' + k }, add = { t: 'add', key: '+.' + k };
    if (m.normPos === 'pre') out.push(res, n(k), s, add);
    else out.push(res, s, add, n(k));
  });
  return out;
}

function embedSteps(m, p = '') {
  const s = [];
  const vocab = short(m.vocab), w2v = m.tokens === 'w2v' ? { capsule: W2V } : {};
  if (m.table !== m.d) {
    s.push(box(p + 'emb', 'emb', `Embedding ${vocab}×${m.table}`, m.tokens === 'w2v' ? 'vectores Word2Vec · fine-tuning' : 'tabla chica', { w: m.table, ...w2v }));
    s.push(box(p + 'proj', 'emb', `Projection ${m.table}→${m.d}`, 'bottleneck', { w: m.table, w2: m.d }));
  } else {
    const parts = [m.tokens === 'w2v' ? 'Word2Vec · fine-tuning' : '', m.scale ? '×√d' : '', m.encdec ? 'compartido en/es' : ''].filter(Boolean);
    s.push(box(p + 'emb', 'emb', `Embedding ${vocab}×${m.d}`, parts.join(' · '), { w: m.d, ...w2v }));
  }
  if (m.pos === 'sin') s.push(box(p + 'pe', 'pe', '+ sinusoidal positional encoding', 'sumado al embedding', { w: m.d }));
  return s;
}

function outSteps(m) {
  const s = [];
  if (m.finalNorm) s.push(box('fnorm', m.norm, `${normName(m)} final`, '', { w: m.d }));
  if (m.table !== m.d) s.push(box('oproj', 'emb', `Projection ${m.d}→${m.table}`, 'vuelve al ancho del embedding', { w: m.d, w2: m.table }));
  s.push(m.out === 'tied'
    ? box('out', 'out', `Tied output · Eᵀ (${short(m.vocab)})`, 'weight tying con el embedding', { w: m.table })
    : box('out', 'out', `Dense ${m.d}→${short(m.vocab)}`, 'pesos propios, sin weight tying', { w: m.d }));
  s.push(box('soft', 'io', 'softmax → next token', m.encdec ? 'beam search 4' : ''));
  return s;
}

// Si el modelo hereda el block de otro, devuelve { name, swapped: claves de los nodos que cambió }.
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
      box('in', 'io', m.tokens === 'w2v' ? 'Palabras' : 'Tokens BPE', `vocab ${fmt(m.vocab)} · context window ${m.window}`),
      ...embedSteps(m),
      { t: 'block', key: 'block', n: m.layers, steps: blockSteps(m), base: inherited(m) },
      ...outSteps(m),
    ]];
  }
  const enc = [
    box('enc.in', 'io', 'Oración en inglés (source)', `BPE conjunto ${short(m.vocab)} · ≤ ${m.window} tokens`),
    ...embedSteps(m, 'enc.'),
    { t: 'block', key: 'enc.block', title: 'Encoder', n: m.layers, steps: blockSteps(m, { attn: attnBox(m, 'enc.attn', 'Self-attention', { mask: false }) }), anchor: 'enc' },
  ].map(s => s.t === 'block' ? { ...s, steps: s.steps.map(x => ({ ...x, key: x.key.startsWith('enc.') ? x.key : 'enc.' + x.key })) } : s);
  const dec = [
    box('in', 'io', 'Traducción hasta t (target)', 'shifted right · teacher forcing'),
    ...embedSteps(m),
    { t: 'block', key: 'block', title: 'Decoder', n: m.layers,
      steps: blockSteps(m, { cross: { ...attnBox(m, 'cross', 'Cross-attention', { mask: false, cross: true }), target: 'enc' } }) },
    ...outSteps(m),
  ];
  return [enc, dec];
}

// ---------- dibujo ----------
// Ancho a escala: cada caja mide K px por dimensión, con la misma K para los dos modelos que se comparan. Así un modelo
// más ancho se ve más ancho, una FFN se abre de d_model a ff, y un MoE de 8 experts es 8 FFN lado a lado.
const BW = 236, BH = 40, GAP = 16, PAD = 14, HEAD = 30, BP = 26, EGAP = 4;
// PLY: desfase de cada capa apilada detrás de un block (la profundidad sale de s.n). KMIN: escala mínima; en pantallas
// angostas el diagrama se desliza antes que achicar tanto las cajas que el texto parezca ser su ancho.
const PLY = 4, KMIN = 0.06;
const stack = s => s && s.t === 'block' ? (s.n - 1) * PLY : 0;
let K = 0.4;
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const sig = s => JSON.stringify([s.label, s.sub, s.foot, s.n, s.title]);
const tw = (t, px = 6.7) => t ? String(t).length * px : 0;   // ancho aproximado de un texto
const capText = s => `${s.capsule.name} · pre-trained aparte, modelo propio ↗`;
const isNorm = s => s.kind === 'ln' || s.kind === 'rms';

function boxW(s) {
  if (!s.w) return tw(s.label) + 24;   // entrada/salida: no está a escala
  if (s.t === 'moe') { const E = s.m.moe.experts; return E * s.wm * K + (E - 1) * EGAP + 12; }
  return Math.max(s.w, s.wm || 0, s.w2 || 0) * K;
}

// ancho que ocupa un nodo, con el texto que se sale de una caja angosta
function ext(s) {
  let e = Math.max(boxW(s), tw(s.label) + 10, tw(s.sub, 5.7) + 10, tw(s.foot, 5.7) + 10);
  if (s.capsule) e = Math.max(e, tw(capText(s), 5.6) + 24);
  if (s.t === 'attnx') e = Math.max(e, BW + 8);
  return e;
}

function nodeH(s) {
  if (!s || s.t === 'res') return 0;
  if (s.t === 'add') return 18;
  if (s.capsule) return BH + 30;
  if (s.t === 'moe') return 148;
  if (s.t === 'attnx') return s.rope ? 164 : 148;
  if (s.t === 'hex') return 46;
  return isNorm(s) && !s.sub ? 26 : BH;
}

// Alinea dos columnas por clave (subsecuencia común más larga): el mismo componente queda a la misma altura en los dos
// modelos, y donde uno no lo tiene queda un hueco.
function align(A, B) {
  const n = A.length, m = B.length, L = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
    L[i][j] = A[i].key === B[j].key ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const pair = (a, b) => { const s = a || b; return s.t === 'block' ? { a, b, inner: align(a ? a.steps : [], b ? b.steps : []) } : { a, b }; };
  const rows = [];
  let i = 0, j = 0;
  while (i < n || j < m) {
    if (i < n && j < m && A[i].key === B[j].key) rows.push(pair(A[i++], B[j++]));
    else if (j >= m || (i < n && L[i + 1][j] >= L[i][j + 1])) rows.push(pair(A[i++], null));
    else rows.push(pair(null, B[j++]));
  }
  return rows;
}

const kindOf = r => (r.a || r.b).t;
const gapBefore = (r, first) => { const t = kindOf(r); return t === 'res' ? 0 : t === 'add' ? GAP / 2 : first ? 0 : GAP; };
const blockH = r => HEAD + rowsH(r.inner) + PAD;   // alto de una capa del block
const rowH = r => r.inner ? blockH(r) + Math.max(stack(r.a), stack(r.b)) : Math.max(nodeH(r.a), nodeH(r.b));
function rowsH(rows) {
  let y = 0, first = true;
  for (const r of rows) { y += gapBefore(r, first) + rowH(r); if (kindOf(r) !== 'res') first = false; }
  return y;
}
const innerExt = (rows, side) => Math.max(0, ...rows.map(r => r[side] && !r.inner ? ext(r[side]) : 0));
const blockTitle = s => s.base
  ? `${s.base.swapped.length ? '' : '= '}block de ${s.base.name}${s.base.swapped.length ? ', con un cambio' : ''} · × ${s.n}`
  : `${s.title ? s.title + ' ' : ''}block × ${s.n}`;
const blockW = (r, side) => Math.max(innerExt(r.inner, side) + 2 * BP, tw(blockTitle(r[side]), 6.4) + 24);
const colW = (rows, side) => Math.max(0, ...rows.map(r => !r[side] ? 0 : r.inner ? blockW(r, side) + 2 * stack(r[side]) : ext(r[side])));

const hexPts = (cx, top, h, w, wm) => [[cx - w / 2, top], [cx + w / 2, top], [cx + wm / 2, top + h / 2], [cx + w / 2, top + h],
  [cx - w / 2, top + h], [cx - wm / 2, top + h / 2]].map(p => p.map(v => v.toFixed(1)).join(',')).join(' ');
const edge = (cx, y1, y2, ctx) => y2 - y1 > 3 ? `<line class="edge" x1="${cx}" y1="${y1}" x2="${cx}" y2="${y2}" marker-end="url(#ah-${ctx.uid})"/>` : '';
const label = (s, cx, y) => `<text class="lb" x="${cx}" y="${y}" text-anchor="middle">${esc(s.label)}</text>` +
  (s.sub ? `<text class="sb" x="${cx}" y="${y + 14}" text-anchor="middle">${esc(s.sub)}</text>` : '');

// Dibuja las filas alineadas de un lado ('a' o 'b') centradas en cx desde y.
function drawRows(rows, side, cx, y, ctx) {
  let svg = '', prev = null, first = true, firstTop = null;
  const res = [], other = side === 'a' ? 'b' : 'a';
  for (const r of rows) {
    const s = r[side], t = kindOf(r), top0 = y + gapBefore(r, first), H = rowH(r);
    if (t !== 'res') first = false;
    y = top0 + H;
    if (!s) continue;
    if (t === 'res') { res.push(prev === null ? top0 - 8 : prev + GAP / 2); continue; }
    const h = r.inner ? blockH(r) + stack(s) : nodeH(s), top = r.inner ? top0 : top0 + (H - h) / 2;
    if (firstTop === null) firstTop = top;
    if (prev !== null) svg += edge(cx, prev, top - 2, ctx);
    prev = top + h;
    if (t === 'add') {
      const cy = top + 9, from = res.pop(), rx = cx + ctx.resX;
      svg += `<path class="res" d="M${cx} ${from} H${rx} V${cy} H${cx + 11}" marker-end="url(#ah-${ctx.uid})"/>` +
        `<g class="add"><title>Conexión residual: suma la entrada de la subcapa a su salida.</title><circle cx="${cx}" cy="${cy}" r="9"/>` +
        `<path d="M${cx - 5} ${cy}h10M${cx} ${cy - 5}v10"/></g>`;
      continue;
    }
    const diff = ctx.compare && (!r[other] || sig(r[other]) !== sig(s));
    if (r.inner) {
      const bw = blockW(r, side), x = cx - bw / 2, ch = blockH(r), deep = stack(s);
      // una lámina por cada capa de más, detrás de la primera (la más honda se dibuja antes)
      let plies = '';
      for (let i = s.n - 1; i > 0; i--)
        plies += `<rect class="ply" x="${x + i * PLY}" y="${top + i * PLY}" width="${bw}" height="${ch}" rx="12"/>`;
      const inner = drawRows(r.inner, side, cx, top + HEAD, { ...ctx, resX: innerExt(r.inner, side) / 2 + 10, swapped: s.base ? s.base.swapped : [] });
      svg += `<g class="block${diff ? ' diff' : ''}${s.base ? ' inh' : ''}"><title>Se repite ${s.n} veces: la salida de una capa es la entrada de la siguiente.${s.base ? ` Es el block de ${s.base.name}${s.base.swapped.length ? ' con un componente cambiado (marcado "nuevo")' : ', sin cambios'}.` : ''}</title>` +
        `${plies}<rect x="${x}" y="${top}" width="${bw}" height="${ch}" rx="12"/><text class="bt" x="${x + 10}" y="${top + 19}">${esc(blockTitle(s))}</text></g>` +
        edge(cx, top, (inner.firstTop ?? top + HEAD) - 2, ctx) +
        (inner.last !== null && !s.anchor ? `<line class="edge" x1="${cx}" y1="${inner.last}" x2="${cx}" y2="${top + ch + deep}"/>` : '') + inner.svg;
      if (s.anchor) ctx.anchors[side + ':' + s.anchor] = { x: x + bw + deep, y: top + ch / 2 };
      continue;
    }
    svg += drawNode(s, cx, top, h, diff, ctx);
  }
  return { svg, firstTop, last: prev };
}

function drawNode(s, cx, top, h, diff, ctx) {
  const e = ext(s);
  let svg = `<g class="node k-${s.kind}${diff ? ' diff' : ''}"><title>${esc(tip(s.kind))}</title>`;
  if (s.capsule) {   // un modelo propio entrenado aparte, metido como pieza de este
    const cw = Math.max(boxW(s), tw(capText(s), 5.6) + 8) + 16;
    svg += `<a href="${s.capsule.href}"><g class="capsule"><title>${esc(tip('w2v'))}</title>` +
      `<rect x="${cx - cw / 2}" y="${top}" width="${cw}" height="${h}" rx="10"/>` +
      `<text class="ct" x="${cx}" y="${top + 15}" text-anchor="middle">${esc(capText(s))}</text></g></a>`;
    top += 22; h = BH;
  }
  const w = boxW(s), x = cx - w / 2;
  if (s.t === 'moe') svg += moeShape(s, cx, top, h);
  else if (s.t === 'hex') svg += `<polygon class="nb" points="${hexPts(cx, top, h, s.w * K, s.wm * K)}"/>` + label(s, cx, top + h / 2 - 2);
  else if (s.w2) svg += `<polygon class="nb" points="${[[cx - s.w * K / 2, top], [cx + s.w * K / 2, top], [cx + s.w2 * K / 2, top + h], [cx - s.w2 * K / 2, top + h]].map(p => p.join(',')).join(' ')}"/>` + label(s, cx, top + 17);
  else {
    const bh = s.t === 'attnx' ? BH : h;   // con detalle, la caja mide lo mismo; el panel de abajo no está a escala
    svg += `<rect class="nb" x="${x}" y="${top}" width="${w}" height="${bh}" rx="${s.w ? 4 : h / 2}"/>`;
    if (s.heads && w / s.heads >= 3)
      for (let i = 1; i < s.heads; i++) svg += `<line class="head" x1="${x + i * w / s.heads}" y1="${top + 2}" x2="${x + i * w / s.heads}" y2="${top + bh - 2}"/>`;
    if (s.t === 'attnx') svg += `<rect class="zoom" x="${cx - BW / 2}" y="${top + BH + 4}" width="${BW}" height="${h - BH - 4}" rx="6"/>`;
    svg += label(s, cx, s.t === 'attnx' ? top + 17 : s.sub ? top + h / 2 - 2 : top + h / 2 + 4);
    if (s.t === 'attnx') svg += attnInner(s, cx, top + BH + 10);
  }
  if (diff) svg += `<text class="neq" x="${cx - e / 2 - 4}" y="${top + 18}" text-anchor="end">≠</text>`;
  if (ctx.swapped && ctx.swapped.includes(s.key)) svg += `<g class="pill new"><rect x="${cx - e / 2}" y="${top - 9}" width="44" height="16" rx="8"/>` +
    `<text x="${cx - e / 2 + 22}" y="${top + 3}" text-anchor="middle">nuevo</text></g>`;
  if (s.target) ctx.links.push({ from: ctx.side + ':' + s.target, x: cx - Math.max(w, tw(s.label) + 10, s.t === 'attnx' ? BW : 0) / 2, y: top + h / 2 });
  return svg + '</g>';
}

// atención por dentro (Vaswani et al. 2017 §3.2): projections, scaled dot-product, mask, softmax y mezcla de V
function attnInner(s, cx, y) {
  const mini = (x, w, t) => `<rect class="mini" x="${x}" y="${y}" width="${w}" height="20" rx="4"/>` +
    `<text class="mt" x="${x + w / 2}" y="${y + 14}" text-anchor="middle">${t}</text>`;
  const x0 = cx - (BW - 20) / 2, w3 = (BW - 20 - 12) / 3;
  const src = s.cross ? ['W_Q·x', 'W_K·enc', 'W_V·enc'] : ['W_Q·x', 'W_K·x', 'W_V·x'];
  let g = '';
  src.forEach((t, i) => { g += mini(x0 + i * (w3 + 6), w3, t + (s.rope && i < 2 ? ' ⟲' : '')); });
  const row = (dy, t) => { y += dy; g += mini(x0, BW - 20, t); };
  row(24, `QKᵀ / √${s.hd}${s.mask ? ' + causal mask' : ''}`);
  row(24, 'softmax por fila → attention weights');
  row(24, 'weights · V por head → concat → W_O');
  if (s.rope) g += `<text class="sb" x="${cx}" y="${y + 34}" text-anchor="middle">⟲ = rotación RoPE según la posición</text>`;
  return g;
}

// MoE: router arriba y E experts lado a lado, cada uno del mismo ancho que la FFN de un modelo denso igual
function moeShape(s, cx, top, h) {
  const E = s.m.moe.experts, ew = s.wm * K, span = E * ew + (E - 1) * EGAP, x0 = cx - span / 2, act = 2 % E;
  const ry = top + 36, ey = top + 66, eh = 40, my = ey + eh + 14;
  let g = `<rect class="nb" x="${x0 - 6}" y="${top}" width="${span + 12}" height="${h}" rx="6"/>` + label(s, cx, top + 15) +
    `<rect class="mini" x="${cx - 26}" y="${ry}" width="52" height="16" rx="4"/><text class="mt" x="${cx}" y="${ry + 12}" text-anchor="middle">router</text>`;
  for (let i = 0; i < E; i++) {
    const ec = x0 + i * (ew + EGAP) + ew / 2, on = i === act ? ' on' : '';
    g += `<line class="fan${on}" x1="${cx}" y1="${ry + 16}" x2="${ec}" y2="${ey}"/>` +
      `<polygon class="exp${on}" points="${hexPts(ec, ey, eh, s.w * K, ew)}"/>` +
      `<line class="fan${on}" x1="${ec}" y1="${ey + eh}" x2="${cx}" y2="${my}"/>`;
  }
  return g + `<text class="sb" x="${cx}" y="${my + 14}" text-anchor="middle">${esc(s.foot)}</text>`;
}

// Diagrama de uno o dos modelos en un mismo SVG: misma escala y filas alineadas. `width` es el ancho disponible.
function diagram(a, b, width = 900) {
  const cols = { a: columns(a), b: b ? columns(b) : [] };
  const n = Math.max(cols.a.length, cols.b.length), lay = { a: [], b: [] };
  for (let i = 0; i < n; i++) {   // se alinean desde la última columna (el decoder)
    const ca = cols.a[cols.a.length - n + i], cb = cols.b[cols.b.length - n + i];
    const rows = align(ca || [], cb || []);
    if (ca) lay.a.push(rows);
    if (cb) lay.b.push(rows);
  }
  const sides = b ? ['a', 'b'] : ['a'], CG = 36, MG = 56;
  // K se ajusta solo con las partes a escala: el texto no se achica, y si no cabe se sale de la caja
  const scaled = (rows, sd) => Math.max(0, ...rows.map(r => !r[sd] ? 0 : r.inner ? scaled(r.inner, sd) + 2 * BP + 2 * stack(r[sd]) : r[sd].w ? boxW(r[sd]) : 0));
  K = 0;
  const text = Object.fromEntries(sides.map(sd => [sd, lay[sd].map(rows => colW(rows, sd))]));   // ancho del texto solo
  const total = () => 32 + sides.reduce((t, sd) => t + lay[sd].reduce((u, rows, i) => u + Math.max(scaled(rows, sd), text[sd][i]) + CG, 0), 0) - CG + (b ? MG : 0);
  K = 0.42;
  while (total() > width && K > KMIN) K = Math.max(KMIN, K * 0.97);
  const uid = a.id + Math.random().toString(36).slice(2, 7);
  const ctx = { uid, compare: !!b && a !== b, anchors: {}, links: [] };
  const y0 = b ? 34 : 12;
  let svg = '', x = 16, maxY = 0;
  sides.forEach((sd, si) => {
    if (si) { svg += `<line class="sep" x1="${x + MG / 2 - CG / 2}" y1="4" x2="${x + MG / 2 - CG / 2}" y2="@H"/>`; x += MG - CG; }
    const start = x;
    lay[sd].forEach(rows => {
      const w = colW(rows, sd), cx = x + w / 2;
      const r = drawRows(rows, sd, cx, y0, { ...ctx, side: sd });
      svg += r.svg; maxY = Math.max(maxY, y0 + rowsH(rows)); x += w + CG;
    });
    if (b) svg += `<text class="mh" x="${(start + x - CG) / 2}" y="18" text-anchor="middle">${si ? 'B' : 'A'} · ${esc((si ? b : a).name)}</text>`;
  });
  for (const l of ctx.links) {   // cross-attention: del encoder al decoder
    const p = ctx.anchors[l.from];
    if (p) svg += `<path class="xlink" d="M${p.x} ${p.y} C${p.x + 40} ${p.y}, ${l.x - 40} ${l.y}, ${l.x - 2} ${l.y}" marker-end="url(#ah-${uid})"/>`;
  }
  // barra de escala
  const dim = [2048, 1024, 512, 256, 128, 64, 32].find(v => v * K <= 150) || 32, sy = maxY + 22;
  const note = `${dim} dimensiones · punteado: sin escala`;
  svg += `<g class="scale"><path d="M16 ${sy - 4}v8M16 ${sy}h${dim * K}M${16 + dim * K} ${sy - 4}v8"/>` +
    `<text class="sb" x="${22 + dim * K}" y="${sy + 4}">${note}</text></g>`;
  const W = Math.max(x - CG + 16, 380, 22 + dim * K + tw(note, 5.9) + 8), H = sy + 14;
  return `<svg class="arch" width="${W.toFixed(0)}" viewBox="0 0 ${W.toFixed(0)} ${H}" role="img" aria-label="Diagrama de ${esc(a.name)}${b ? ' y ' + esc(b.name) : ''}">` +
    `<defs><marker id="ah-${uid}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">` +
    `<path d="M0 0L8 4L0 8z" class="ahp"/></marker></defs>${svg.replace(/@H/g, H - 26)}</svg>`;
}

// ---------- dónde están los parámetros ----------
// Cuenta exacta según el código de los notebooks (attention sin bias salvo Vero; FFN ReLU con bias; SwiGLU sin bias;
// tied output con bias). Coincide con model.count_params() de cada notebook: lo comprueba check() abajo.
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

const PART = [['emb', 'emb', 'embedding'], ['attn', 'attn', 'attention'], ['norm', 'ln', 'norms'],
  ['ffn', 'ffn', 'FFN'], ['router', 'moe', 'router'], ['out', 'out', 'output']];

function paramBar(m) {
  const { parts, total, active } = paramParts(m);
  const ffnKind = m.moe ? 'moe' : m.act === 'swiglu' ? 'glu' : 'ffn';
  const seg = PART.filter(([k]) => parts[k]).map(([k, kind, name]) => {
    kind = k === 'ffn' ? ffnKind : k === 'norm' ? m.norm : kind;
    const pct = parts[k] / total * 100;
    const label = k === 'ffn' && m.moe ? `${m.moe.experts} experts` : name;
    return { k, kind, pct, label, n: parts[k] };
  });
  const bar = seg.map(x => `<span class="k-${x.kind}" style="width:${x.pct}%" title="${x.label}: ${fmt(x.n)} (${x.pct.toFixed(1).replace('.', ',')} %)"></span>`).join('');
  const leg = seg.filter(x => x.pct >= 1).map(x => `<span class="k-${x.kind}">${x.label} ${Math.round(x.pct)} %</span>`).join('');
  const act = m.moe ? ` · <b>${short(active)}</b> activos por token (${Math.round(active / total * 100)} %): el router usa 1 expert de ${m.moe.experts}` : '';
  return `<div class="pbar-wrap"><div class="meta">Dónde están los ${m.approx ? '~' : ''}${short(total)} parámetros${act}</div>` +
    `<div class="pbar">${bar}</div><div class="legend small">${leg}</div></div>`;
}

// ---------- forma: ancho contra profundidad ----------
// Misma escala para todos los modelos: el ancho del rectángulo es d_model y el alto, el número de capas.
const depth = m => m.encdec ? m.layers * 2 : m.layers;
const SX = 200 / 768, SY = 9;

function shapeGlyph(m, maxL = depth(m)) {
  const w = m.d * SX, L = depth(m), W = 220, H = maxL * SY + 4;
  let g = '';
  for (let i = 0; i < L; i++) g += `<rect class="layer${m.encdec && i < m.layers ? ' enc' : ''}" x="${(W - w) / 2}" y="${H - (i + 1) * SY}" width="${w}" height="${SY - 2}" rx="1.5"/>`;
  return `<div class="shape"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Forma: d_model ${m.d}, ${L} layers">${g}</svg>` +
    `<span class="meta">forma · d_model ${m.d} × ${L} layers${m.encdec ? ' (6 encoder + 6 decoder)' : ''} · d/L = ${Math.round(m.d / L)}</span></div>`;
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
  g += `<text class="sb" x="${(W + l) / 2}" y="${H - 4}" text-anchor="middle">d_model →</text>` +
    `<text class="sb" transform="translate(11 ${(H - bo) / 2}) rotate(-90)" text-anchor="middle">layers →</text>`;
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
    g += `<g class="pt ${hot}"><title>${esc(ms.map(z => z.name).join(', '))}: d_model ${m.d}, ${depth(m)} layers</title>` +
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
  ['test_word_ppl', 'word-level perplexity', true, x => x.toFixed(0)],
  ['test_acc', 'next-token accuracy', false, x => (x * 100).toFixed(1) + ' %'],
  ['lambada_acc', 'LAMBADA', false, x => (x * 100).toFixed(1) + ' %'],
  ['blimp', 'BLiMP (gramática)', false, x => (x * 100).toFixed(1) + ' %'],
  ['commonsense', 'commonsense (4 tests)', false, x => (x * 100).toFixed(1) + ' %'],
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
function rows(m) {
  const p = m.active
    ? `${m.approx ? '~' : ''}${short(m.params)} totales · ${m.approx ? '~' : ''}${short(m.active)} activos por token`
    : `${m.approx ? '~' : ''}${m.approx ? short(m.params) : fmt(m.params)}`;
  return [
    ['Arquitectura', m.encdec ? 'Encoder-decoder (traductor)' : 'Decoder-only (language model)'],
    ['Tokens', m.tokens === 'w2v' ? `Palabras de Word2Vec (${fmt(m.vocab)})` : `Byte-level BPE (${fmt(m.vocab)})`],
    ['Context window', `${m.window} ${m.tokens === 'w2v' ? 'palabras' : 'tokens'}`],
    ['d_model', m.d],
    ['Layers', m.encdec ? `${m.layers} encoder + ${m.layers} decoder` : m.layers],
    ['Heads', `${m.heads} × ${m.d / m.heads} (head dim)`],
    ['FFN', m.moe ? `MoE: ${m.moe.experts} experts SwiGLU de ${m.ff}, top-${m.moe.top}`
      : m.act === 'swiglu' ? `SwiGLU ${m.ff}` : `ReLU ${m.ff} (${dec(+(m.ff / m.d).toFixed(1))}×)`],
    ['Norm', `${normName(m)} ${m.normPos}-norm${m.finalNorm ? ' + final norm' : ''}`],
    ['Positional encoding', m.pos === 'rope' ? 'RoPE (rota Q y K)' : 'Sinusoidal, sumado al embedding'],
    ['Embedding', m.table !== m.d ? `Tabla de ${m.table} + projection (bottleneck)` : `d_model completo${m.scale ? ' ×√d' : ''}`],
    ['Output', m.out === 'tied' ? 'Weight tying con el embedding' : 'Dense propia'],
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

function card(m, maxL) {
  return `<article class="card arch-card"><header><b>${esc(m.name)}</b><span class="tag">${esc(m.family)}</span></header>` +
    `<p class="meta">${esc(m.change)} · <a href="${NB}${m.nb}">notebook</a></p>` +
    (BASE[m.id] && !inherited(m).swapped.length ? `<p class="meta"><b>Arquitectura idéntica a ${esc(byId(BASE[m.id]).name)}</b>: lo que cambia es el entrenamiento o los datos.</p>` : '') +
    shapeGlyph(m, maxL) + paramBar(m) + '</article>';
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
  const maxL = Math.max(depth(a), b ? depth(b) : 0);
  $('arch-cards').className = b ? 'arch-grid two' : 'arch-grid';
  $('arch-cards').innerHTML = card(a, maxL) + (b ? card(b, maxL) : '');
  drawDiagram();
  $('arch-table').innerHTML = table(a, b);
  $('arch-results').innerHTML = results(a, b);
  $('arch-shape').innerHTML = shapeMap(a, b);
  if (location.hash.startsWith('#arquitecturas')) history.replaceState(null, '', `#arquitecturas?a=${a.id}${b ? `&b=${b.id}` : ''}`);
}

function drawDiagram() {
  const a = byId($('arch-a').value), b = byId($('arch-b').value) || null, el = $('arch-diagrams');
  el.innerHTML = diagram(a, b && b !== a ? b : null, Math.max(el.clientWidth || 900, 560));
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
  $('arch-legend').innerHTML = [['emb', 'embedding / output'], ['pe', 'positional encoding'], ['ln', 'LayerNorm'], ['rms', 'RMSNorm'],
    ['attn', 'attention'], ['ffn', 'FFN ReLU'], ['glu', 'SwiGLU'], ['moe', 'MoE'], ['w2v', 'Word2Vec (modelo dentro del modelo)']]
    .map(([k, t]) => `<a class="k-${k}" href="${REF[k][1]}" title="${esc(tip(k))}">${t}</a>`).join('');
  $('arch-detail').addEventListener('change', e => { DETAIL = e.target.checked; render(); });
  let lastW = 0, timer;
  addEventListener('resize', () => {   // la escala depende del ancho disponible
    clearTimeout(timer);
    timer = setTimeout(() => { const w = $('arch-diagrams').clientWidth; if (w && Math.abs(w - lastW) > 30) { lastW = w; drawDiagram(); } }, 150);
  });
  render();
  lastW = $('arch-diagrams').clientWidth;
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
