// Tabla de benchmarks: datos en benchmarks.json, dibujados por graficos.js.
import { benchCharts } from './graficos.js';
import { $ } from './util.js';

// versiones sin pesos evaluables todavía: salen en la tabla con el motivo
const PENDING = [
  ['Andes v1', 'no aprende: post-norm con 6 capas y LR 1e-3 sin warmup se queda prediciendo la palabra más común (val acc 0.09; Xiong et al. 2020). Andes v2 lo corrigió con pre-norm y 4 capas; no se reentrena', 'Andes v2'],];

// lo que agregó cada modelo respecto del anterior: [técnica, paper, url] (sin paper = cambio propio de datos/escala)
const A = (t, a) => `<a href="${a}">${t}</a>`;
const IMPROVEMENTS = {
  w2v_17: ['Embeddings Word2Vec + Dense', A('Mikolov et al. 2013', 'https://arxiv.org/abs/1301.3781')],
  rnn_18: ['RNN manual', A('Elman 1990', 'https://doi.org/10.1207/s15516709cog1402_1')],
  rnn_19: ['BPTT truncado + gradient clipping', A('Pascanu et al. 2013', 'https://arxiv.org/abs/1211.5063')],
  rnn_attn_20: ['Atención aditiva sobre la RNN', A('Bahdanau et al. 2015', 'https://arxiv.org/abs/1409.0473')],
  sa_21: ['Self-attention (sin RNN)', A('Vaswani et al. 2017', 'https://arxiv.org/abs/1706.03762')],
  sa_21_v2: ['Ventana de 32 palabras', 'propio'],
  sa_21_v3: ['Embeddings entrenables', 'propio'],
  mini_22: ['Bloques apilados + FFN + máscara causal', A('Vaswani et al. 2017', 'https://arxiv.org/abs/1706.03762')],
  mini_22_v2: ['Word2Vec entrenable', 'propio'],
  mini_23: ['Warmup lineal del LR', A('Vaswani et al. 2017 §5.3', 'https://arxiv.org/abs/1706.03762')],
  mini_23_v2: ['Vocabulario 9.2K (Word2Vec v4)', 'propio'],
  mini_23_v3: ['Teacher forcing en todas las posiciones', A('Williams &amp; Zipser 1989', 'https://doi.org/10.1162/neco.1989.1.2.270')],
  andes_v2: ['Pre-norm', A('Xiong et al. 2020', 'https://arxiv.org/abs/2002.04745')],
  andes_v3: ['4× datos (20M chars)', 'propio'],
  andes_v4: ['float32 en vez de fp16 (NaN)', A('Micikevicius et al. 2018', 'https://arxiv.org/abs/1710.03740')],
  ezeiza_v1: ['Más ancho que profundo (9M)', A('The Depth Delusion, 2026', 'https://arxiv.org/abs/2601.20994')],
  ezeiza_v2: ['Split sin fuga + &lt;unk&gt;', 'propio'],
  ezeiza_v3: ['Weight tying + coseno', A('Press &amp; Wolf 2017', 'https://arxiv.org/abs/1608.05859') + ' · ' + A('Loshchilov &amp; Hutter 2017', 'https://arxiv.org/abs/1608.03983')],
  ezeiza_v4: ['4× datos y contexto 256', 'propio'],
  florianopolis: ['Tokenizador BPE a nivel de bytes', A('Sennrich et al. 2016', 'https://arxiv.org/abs/1508.07909') + ' · ' + A('Radford et al. 2019 (GPT-2)', 'https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf')],
  florianopolis_v2: ['Más params contra el underfitting', 'propio'],
  florianopolis_v3: ['Texto limpio, más datos únicos', 'propio'],
  florianopolis_v4: ['Sin cuello de 128 dims, sin dropout, AdamW', A('Yang et al. 2018', 'https://arxiv.org/abs/1711.03953') + ' · ' + A('Godey et al. 2024', 'https://arxiv.org/abs/2404.07647') + ' · Liu, Bauer &amp; Manning 2025 · ' + A('Loshchilov &amp; Hutter 2019', 'https://arxiv.org/abs/1711.05101')],
  florianopolis_v5: ['Tamaño Chinchilla, ~4 epochs, LR de Kaplan, bf16', A('Hoffmann et al. 2022', 'https://arxiv.org/abs/2203.15556') + ' · ' + A('Muennighoff et al. 2023', 'https://arxiv.org/abs/2305.16264') + ' · ' + A('Kaplan et al. 2020', 'https://arxiv.org/abs/2001.08361') + ' · ' + A('Kalamkar et al. 2019', 'https://arxiv.org/abs/1905.12322')],
  biscay: ['Datos educativos (FineWeb-Edu)', A('Penedo et al. 2024', 'https://arxiv.org/abs/2406.17557')],
  biscay_v2: ['Annealing con WikiText al final', A('Blakeney et al. 2024', 'https://arxiv.org/abs/2406.03476')],
  biscay_v3: ['RoPE + RMSNorm + SwiGLU', A('Su et al. 2021', 'https://arxiv.org/abs/2104.09864') + ' · ' + A('Zhang &amp; Sennrich 2019', 'https://arxiv.org/abs/1910.07467') + ' · ' + A('Shazeer 2020', 'https://arxiv.org/abs/2002.05202')],
  schiphol_v2: ['Mixture of Experts (top-1)', A('Fedus et al. 2021 (Switch)', 'https://arxiv.org/abs/2101.03961')],
};

export async function benchmarks() {
  let data;
  try { data = await (await fetch('benchmarks.json', { cache: 'no-cache' })).json(); } catch { return; }
  // todo ranking en "mayor es mejor": bytes por bit = 1 / bits por byte
  for (const m of data.models) {
    m.test_bytes_per_bit = m.test_bpb == null ? null : 1 / m.test_bpb;
    m.fineweb_bytes_per_bit = m.fineweb_bpb == null ? null : 1 / m.fineweb_bpb;
    // sentido común normalizado por el azar de cada examen: (acc − azar) / (1 − azar), 0 = azar, 1 = perfecto.
    // propio: sin esto, 50% en un examen de 4 opciones (muy bueno) y 50% en uno de 2 (azar) promediaban igual
    const CHANCE = { hellaswag: 0.25, piqa: 0.5, arc_easy: 0.25, sciq: 0.25 };  // n.º de opciones de cada examen
    const parts = Object.entries(CHANCE).filter(([k]) => m[k] != null).map(([k, c]) => (m[k] - c) / (1 - c));
    m.commonsense = parts.length === 4 ? parts.reduce((a, b) => a + b) / 4 : null;
  }
  const pct = v => v == null ? null : (100 * v).toFixed(1) + '%';
  const cols = [
    ['Modelo', m => m.title],
    ['Mejora', m => IMPROVEMENTS[m.id]?.[0]],
    ['Paper', m => IMPROVEMENTS[m.id]?.[1]],
    ['Params', m => (m.params / 1e6).toFixed(1) + 'M' + (m.active_params ? ` (${(m.active_params / 1e6).toFixed(1)}M activos)` : '')],
    ['Train', m => m.train_chars == null ? '0.19M chars' : Math.round(m.train_chars / 1e6) + 'M chars'],
    ['Datos', m => m.train_chars == null ? 'gaianet/london' : ['Biscay', 'Schiphol'].includes(m.family) ? 'WikiText-103 + FineWeb-Edu' : 'WikiText-103'],
    ['Test bytes/bit', m => m.test_bytes_per_bit?.toFixed(3), 'max'],
    ['FineWeb bytes/bit', m => m.fineweb_bytes_per_bit?.toFixed(3), 'max'],
    ['Test ppl/palabra', m => m.test_word_ppl == null ? null : `${m.test_word_ppl.toFixed(1)} (${pct(m.test_coverage)} cob.)`],
    ['BLiMP en vocab', m => pct(m.blimp_covered), 'max'],
    ['BLiMP todo', m => pct(m.blimp), 'max'],
    ['LAMBADA', m => pct(m.lambada_acc), 'max'],
    ['HellaSwag', m => pct(m.hellaswag), 'max'],
    ['PIQA', m => pct(m.piqa), 'max'],
    ['ARC-Easy', m => pct(m.arc_easy), 'max'],
    ['SciQ', m => pct(m.sciq), 'max'],
    ['Sentido común', m => pct(m.commonsense), 'max'],
  ];
  const raw = { 'Test bytes/bit': 'test_bytes_per_bit', 'FineWeb bytes/bit': 'fineweb_bytes_per_bit', 'BLiMP en vocab': 'blimp_covered', 'BLiMP todo': 'blimp', 'LAMBADA': 'lambada_acc',
    'HellaSwag': 'hellaswag', 'PIQA': 'piqa', 'ARC-Easy': 'arc_easy', 'SciQ': 'sciq', 'Sentido común': 'commonsense' };
  // columnas clave (tabla resumida): exámenes externos, que no favorecen al dataset de entrenamiento
  // (bytes/bit en WikiText/FineWeb premia a quien entrenó con esa distribución); el resto solo con la tabla expandida
  const KEY_COLS = new Set(['Modelo', 'Params', 'Train', 'BLiMP en vocab', 'LAMBADA', 'Sentido común']);
  const xc = name => KEY_COLS.has(name) ? '' : ' extra';
  const best = {};
  for (const [name, , dir] of cols) {
    if (!dir) continue;
    const vals = data.models.map(m => m[raw[name]]).filter(v => v != null);
    best[name] = dir === 'min' ? Math.min(...vals) : Math.max(...vals);
  }
  const table = $('#bench-table');
  const pending = PENDING.filter(([t]) => !data.models.some(m => m.title.startsWith(t)));
  const pendingRow = ([t, why]) => `<tr><td>${t}</td><td class="na" colspan="${cols.length - 1}" style="text-align:left">${why}</td></tr>`;
  table.innerHTML = '<thead><tr>' + cols.map(c => `<th class="${xc(c[0])}">${c[0]}</th>`).join('') + '</tr></thead><tbody>' +
    data.models.map(m => pending.filter(p => p[2] && m.title.startsWith(p[2])).map(pendingRow).join('') + '<tr>' + cols.map(([name, f]) => {
      const v = f(m);
      const cls = v == null ? 'na' : (raw[name] && m[raw[name]] === best[name] ? 'best' : '');
      return `<td class="${cls}${xc(name)}">${v ?? '—'}</td>`;
    }).join('') + '</tr>').join('') +
    // filas sin datos (PENDING): van justo antes del modelo `before` (orden de versiones), o al final
    pending.filter(p => !p[2] || !data.models.some(m => m.title.startsWith(p[2]))).map(pendingRow).join('') + '</tbody>';
  const d = data.datasets;
  $('#bench-meta').textContent = `WikiText-103 test: ${d.test.articles} artículos, ${(d.test.chars / 1e6).toFixed(2)}M chars · ` +
    `BLiMP: ${d.blimp.pairs.toLocaleString()} pares (${d.blimp.covered.toLocaleString()} en vocab) · ` +
    (d.fineweb ? `FineWeb-Edu held-out: ${(d.fineweb.chars / 1e6).toFixed(2)}M chars · ` : '') +
    `LAMBADA: ${d.lambada.passages.toLocaleString()} pasajes · ` +
    (d.hellaswag ? `HellaSwag ${d.hellaswag.items.toLocaleString()} · PIQA ${d.piqa.items.toLocaleString()} · ARC-Easy ${d.arc_easy.items.toLocaleString()} · SciQ ${d.sciq.items.toLocaleString()} ítems · ` : '') +
    `generado ${data.generated}`;
  $('#bench').hidden = false;
  benchCharts(data);
}
