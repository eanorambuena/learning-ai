# Learning AI

**Python 3.12 requerido** — Para TensorFlow, usar entorno `tfenv` con `conda activate tfenv`.

**Qué sigue:** el plan de estudio completo (visión, generativos, RL, post-entrenamiento de LLM, ML clásico) está en [LEARNING_PATH.md](LEARNING_PATH.md).

## Instalación

```bash
make i
```

## Ejecutar scripts Python

```bash
make run file=basics/01_perceptron_mse.py
```

## Estructura

```
├── basics/                     # Scripts Python básicos (01–11)
│   ├── 01_perceptron_mse.py    # Solución analítica con least squares
│   ├── 02_perceptron_gd.py     # Entrenamiento con gradient descent
│   ├── 03_monolayer_nn.py      # Red monocapa con activación
│   ├── 04_bilayer_nn.py        # Red bicapa con capa oculta
│   ├── 05_generic_network.py   # Red genérica N capas
│   ├── 06_pytorch_xor.py       # XOR con PyTorch
│   ├── 07_tensorflow_xor.py    # XOR con TensorFlow
│   ├── 08_keras_xor.py         # XOR con Keras
│   ├── 09_sklearn_xor.py       # XOR con sklearn
│   ├── 10_comparison_circle.py # Comparación frameworks (círculo)
│   ├── 11_onehot_embedding.py  # One-hot embedding manual
│   ├── utils.py                # Funciones comunes
│   ├── test.py                 # Tests binarios: OR, AND, XOR
│   ├── test_numeric.py         # Tests numéricos: ADD, MAXMIN, PROD, DIVMOD
│   ├── visualize.py            # Visualización de fronteras
│   └── plots/                  # Gráficos generados por los tests
├── .env.example                # Variables de entorno (HF_TOKEN, LD_LIBRARY_PATH)
├── .vscode/settings.json       # Configuración VS Code
├── notebooks/
│   ├── nlp/                    # Notebooks de NLP (16–25+)
│   │   ├── 16_word2vec_usage.ipynb
│   │   ├── 17_word2vec_next_word.ipynb
│   │   ├── 18_rnn_manual.ipynb
│   │   ├── 19_rnn_gradient_clipping.ipynb
│   │   ├── 20_rnn_bahdanau_attention.ipynb
│   │   ├── 21_self_attention.ipynb
│   │   ├── 21_v2_self_attention_window32.ipynb
│   │   ├── 21_v3_self_attention_trainable.ipynb
│   │   ├── 22_santiago_mini_transformer.ipynb
│   │   ├── 22_v2_santiago_mini_transformer_moredata_trainable.ipynb
│   │   ├── 23_santiago_mini_transformer_warmup_ls.ipynb
│   │   ├── 23_v2_santiago_mini_transformer_v4.ipynb
│   │   ├── 23_v3_santiago_mini_transformer_v4_teacherforcing.ipynb
│   │   ├── 24_v2_andes2.8Mparams_5Mchars_mini_transformer_colab.ipynb
│   │   ├── 24_v3_andes2.8Mparams_20Mchars_mini_transformer_colab.ipynb
│   │   ├── 24_v4_andes2.8Mparams_20Mchars_mixedFP16.ipynb
│   │   ├── 26_ezeiza9Mparams_50Mchars.ipynb
│   │   ├── 26_v2_ezeiza9Mparams_50Mchars.ipynb
│   │   ├── 26_v3_ezeiza6Mparams_50Mchars.ipynb
│   │   ├── 27_florianopolis6Mparams_200Mchars.ipynb
│   │   ├── 25_cuda_test.ipynb
│   │   ├── nlp_lib/            # Librería compartida
│   │   │   └── __init__.py     # Word2VecLoader class
│   │   └── checkpoints/        # Pesos guardados por modelo
│   │       ├── ezeiza/         # Mejores pesos de Ezeiza
│   │       ├── ezeiza_v2/      # Mejores pesos de Ezeiza v2 (por val_loss)
│   │       ├── ezeiza_v3/      # Mejores pesos de Ezeiza v3 (por val_loss)
│   │       └── florianopolis/  # Mejores pesos + tokenizer.json de Florianópolis
│   └── myWord2Vec/             # Embeddings Word2Vec por versión
│       ├── v1/                 # 11–15 original (gaianet/london, vocab 3K)
│       ├── v2/                 # 15_v2 (gaianet/london, vocab 8K)
│       ├── v3/                 # 15_v3 (wikitext-103, vocab 10K, dim 128)
│       │   └── README.md       # Detalles de implementación
│       └── v4/                 # 15_v4 (wikitext-103, vocab 9K, dim 128, sin filtro)
├── Makefile
├── requirements.txt
└── README.md
```

## Progresión NLP

| Notebook | Modelo | Params | Dim | Window | Layers | Vocab | Chars | Test Acc |
|----------|--------|:-----:|:---:|:------:|:------:|:-----:|:-----:|:--------:|
| 16 | Word2Vec básico | — | 128 | — | — | v1 | 100K | — |
| 17 | Word2Vec + predict | — | 128 | 3 | — | v1 | 100K | — |
| 18 | RNN vanilla | 128 | — | 5 | 1 RNN | v2 | — | 0.403 |
| 19 | RNN + gradient clipping | 128 | — | 64 | 1 RNN | v2 | — | 0.420 |
| 20 | RNN + Bahdanau Attention | 128 | — | 5 | 1 RNN+Att | v2 | — | 0.575 |
| 21 | Self-Attention manual | ~130K | — | 5 | 1 SA | v2 | — | 0.405 |
| 21_v2 | Self-Attention (window=32) | ~130K | — | 32 | 1 SA | v2 | — | 0.104 |
| 21_v3 | Self-Attention (trainable emb) | ~8M | — | 5 | 1 SA | v2 | — | 0.749 |
| 22 | Mini Transformer (causal+last) | ~2.5M | 128 | 5 | 3 SA+FFN | v2 | — | 0.641 |
| 22_v2 | Mini Transformer (trainable emb) | ~8M | 128 | 5 | 3 SA+FFN | v2 | — | **0.755** |
| 23 | + warmup + label smoothing | ~8M | 128 | 5 | 3 SA+FFN | v3 | 50K | 0.139 (stuck: siempre "the"/"and"); reentrenado con `SEED=2`: 0.180 |
| 23_v2 | + Word2Vec v4 | ~8M | 128 | 5 | 3 SA+FFN | v4 | 50K | 0.171 |
| 23_v3 | + Teacher Forcing + W32 | ~8M | 128 | 32 | 3 SA+FFN | v4 | 50K | **0.342** |
| 24 | + 6L post-norm (stuck) | ~3.5M | 128 | 32 | 6 SA+FFN | v4 | 20M | 0.090 (no se reentrena) |
| **24_v2** | **Andes 5M (4L pre-norm)** | **2.8M** | **128** | **32** | **4 SA+FFN** | **v4** | **5M** | **0.372** |
| **24_v3** | **Andes 20M** | **2.8M** | **128** | **32** | **4 SA+FFN** | **v4** | **20M** | **~0.37** |
| 24_v4 | Andes 20M mixedFP16 | 2.8M | 128 | 32 | 4 SA+FFN | v4 | 20M | ppl 67.4 (fp16 → NaN; rehecho en float32) |
| **26_ezeiza** | **Ezeiza 9.1M** | **9.1M** | **320** | **64** | **6 SA+FFN** | **v4** | **50M** | **?** (running) |
| **26_v2_ezeiza** | **Ezeiza v2 (split sin fuga, `<unk>`)** | **9.1M** | **320** | **64** | **6 SA+FFN** | **v4+unk** | **50M** | **?** (reporta perplexity) |
| **26_v3_ezeiza** | **Ezeiza v3 (v2 + weight tying + cosine decay)** | **~6.2M** | **320** | **64** | **6 SA+FFN** | **v4+unk** | **50M** | **?** (reporta perplexity) |
| **27_florianopolis** | **Florianópolis (Ezeiza v3 + BPE a nivel de bytes)** | **~6.0M** | **320** | **64 tokens** | **6 SA+FFN** | **BPE 8K** | **50M** | **?** (reporta bits por byte) |
| **27_v3_florianopolis** | **Florianópolis v3 (texto limpio, 6 epochs)** | **~8.9M** | **360** | **256 tokens** | **6 SA+FFN** | **BPE 8K** | **400M** | **0.351** (val, 1.3459 bits/byte) |

## Hallazgos clave

1. **Embedding trainable es el factor dominante** — 21→21_v3 (+0.344), 22→22_v2 (+0.114)
2. **GlobalAvgPooling + causal mask es destructivo** — último token (22) supera al avg de 0.103 a 0.641
3. **RNN + Bahdanau Attention** — 0.575 con solo 128 params entrenables
4. **Teacher forcing rompe el plateau** — 0.171 (23_v2, last-token) → 0.342 (23_v3, teacher forcing + W32)
5. **Post-norm + 6 capas sin clipnorm diverge** — accuracy plana en 0.09 desde epoch 1. Warmup no ayuda.
6. **Post-norm sin warmup puede caer en el atajo de la palabra más común** — 23 y 24 (Andes v1) quedaron prediciendo siempre "the"/"and" sin importar el contexto. Depende de la inicialización: 23 reentrenado con `SEED=1` volvió a caer, pero con `SEED=2` aprendió (test acc 0.180, ppl 238 en el test oficial con 69% de cobertura) y entra al benchmark (29). 23_v2 tiene la misma arquitectura y su corrida también aprendió. Andes v1 (6 capas) no se reentrena ni entra al benchmark.
7. **Pre-norm + clipnorm destraba profundidad** — 24_v2 con 4 capas pre-norm + Adam(clipnorm=1.0) mejora estable sin warmup.
8. **LR constante > warmup para modelos chicos** — warmup fue contraproducente con 128-dim y 6 capas. LR constante (0.001) funciona mejor.
9. **v4 embeddings** — wikitext-103 con vocab 9K, dim 128, sin filtro `len>1`. Word2VecLoader soporta multi-versión.
10. **Word2VecLoader multi-versión** — `Word2VecLoader(version='v4')` resuelve path relativo a `__file__`, no CWD.
11. **Overlapping windows con stride=1 maximiza datos** — cada char aparece en W ventanas; el modelo aprende de todas las posiciones sin costo extra de memoria. **Pero** combinado con `train_test_split(shuffle=True)` filtra train→test: la ventana *t−1* (en train) contiene 63/64 targets de la ventana *t* (en test). Los test accuracy desde 23_v3 miden en buena parte memorización. 26_v2 separa train/val por bloques contiguos y reporta perplexity.
12. **mixed_float16 en modelos <10M params causa NaN** — ReLU + -1e9 en float16 → inf + (-inf) = NaN. LossScaleOptimizer no puede rescatar forward pass corrupto. float32 es más simple y cabe en 6GB.
13. **LossScaleOptimizer manual = kernel crash** — TF 2.20+ auto-wrap con mixed_float16. Hacerlo manual duplica el wrapper y silencia el crash.
14. **Cache en disco (/tmp) con .cache() reduce I/O** — datasets de 50M chars con shuffle+batch se benefician de cachear el pipeline preprocesado. **Ojo:** `.shuffle().batch().cache()` congela el orden de la primera epoch; el cache va antes del shuffle.
15. **Más datos > más parámetros (hasta saturación)** — Andes 5M→20M chars subió accuracy de ~0.25 a ~0.37 con mismos 2.8M params. El límite de saturación está en ~10-15× los params en chars.
16. **Depth Delusion: width > depth** — Para ~8M params, 6L×320d supera a 8L×256d. El gradiente se desvanece en capas profundas con poca dimensión.

## Proximidad a Transformer Base

- Andes (2.8M) está **23×** más lejos de Transformer Base (65M) que de una RNN simple
- Ezeiza (9.1M) es **7×** más cerca de Transformer Base que Andes
- Florianópolis v5 (19.8M) está al **30%** del camino a Transformer Base
- Biscay v1 (38M, en entrenamiento) lo pone al **~60%**

## Memory bottleneck

`keras.utils.to_categorical()` convierte etiquetas enteras a one-hot (N, vocab_size). Con vocab=3904 y N=28K son ~424 MB; con N=110K ya son ~1.6 GB y la RAM se agota.

**Solución:** usar `SparseCategoricalCrossentropy()` en vez de `CategoricalCrossentropy()` + `to_categorical()`. Las etiquetas siguen siendo enteros y ocupan ~N×4 bytes (~112 KB para 28K). El trade‑off es que `SparseCategoricalCrossentropy()` **no soporta `label_smoothing`** en TF 2.21.

## GPU (CUDA en WSL2)

RTX 3060 (6 GB VRAM) con NVIDIA driver 555.97, CUDA 12.5.

**Requisito:** `LD_LIBRARY_PATH` debe incluir el `lib/` del conda env `tfenv`. Configuración en `.env.example`.

| Plataforma | GPU | Tiempo/epoch (8781 steps, window=32) |
|:-----------|:---:|:------------------------------------:|
| CPU local | — | ~73 min |
| WSL2 RTX 3060 | sí (con fix) | ~3 min |
| Colab T4 | sí | ~3 min |

**Problema conocido:** `WARMUP_STEPS` + post-norm con 6+ capas causa estancamiento. Pre-norm + `clipnorm` + LR constante lo resuelve.

## Pausar y retomar un entrenamiento

Los modelos nuevos (Florianópolis v5-ES, Biscay v2 en adelante) entrenan en tramos de 1000 steps. Al final de cada tramo se guarda un backup (pesos + AdamW) y se sube al GitHub Release `resume-<modelo>` (detalle en [AGENTS.md](AGENTS.md)).

```bash
cd notebooks/nlp
python -m nlp_lib.resume parar schiphol_v2   # pausa segura al final del tramo en curso
python -m nlp_lib.resume ver                 # estado de todos (training.lock.json)
papermill X.ipynb X.ipynb ...                # retomar: el mismo comando de siempre
```

- **`parar`** crea `checkpoints/<modelo>/STOP`. Al cerrar el tramo en curso (≤1000 steps), `model.fit` termina limpio: espera la subida al release, marca `pausado` en el lock y papermill guarda el notebook completo. Las celdas siguientes al entrenamiento se ejecutan igual.
- **No matar el proceso para pausar.** Si papermill estaba escribiendo el `.ipynb`, el archivo queda truncado (ya pasó con Schiphol v2). Si igual hubo que matarlo: restaurar el notebook con `git checkout` y marcarlo con `python -m nlp_lib.resume pausado <modelo>`.
- **Una salida por corrida:** `run_notebook.sh` (skill `entrenar-modelos`) escribe cada corrida en `notebooks/nlp/runs/<notebook>/run_NNN.ipynb` sin tocar el original. Para estudiar todo junto, `join_runs.py <notebook>` copia al original las salidas de todas las corridas, en orden y separadas por `── corrida N ──`.
- Al retomar, se usa el backup más nuevo entre el local y el del release. Los datos dependen solo del step, así que la corrida da exactamente lo mismo que sin corte.
- `parar` solo funciona con entrenamientos lanzados después de agregarse (commit de `nlp_lib/resume.py`), porque el proceso carga el código al arrancar.

## Nombres de las familias de modelos

Cada familia nueva toma el **siguiente nombre de esta lista**, en orden (no se inventan ni se saltan nombres). Se escriben como en su idioma original (Schiphol, no "Schipol").

| # | Familia | Estado |
|---|---|---|
| 1 | Santiago | entrenado: mini transformers (22–23_v3, v1–v5) |
| 2 | Andes | entrenado (v1–v4; antes "Santiago") |
| 3 | Ezeiza | entrenado |
| 4 | Florianópolis | entrenado (v1–v5, v5-ES) |
| 5 | Biscay | v1 entrenado (antes "Schipol"); v2 con *annealing*; v3 con RoPE + RMSNorm + SwiGLU |
| 6 | Schiphol | v1 fallido (loss estancada); v2 = Biscay v3 + MoE (8 expertos top-1) entrenado |
| 7 | Eindhoven | futuro |
| 8 | Maastricht | futuro |

## Roadmap: De MicroLM a Transformer Base (Schiphol)

Nombres de aeropuertos/ciudades que marcan el avance geográfico hacia el paper "Attention Is All You Need" (65M params).

### Fase 0: Fundamentos

| Notebook | Descripción |
|----------|-------------|
| 16 | Word2Vec básico |
| 17 | Word2Vec + predicción |
| 18–20 | RNN manual + gradient clipping + Bahdanau attention |
| 21–21_v3 | Self-attention desde cero |
| 22–23_v3 | Mini transformers |

### Fase 1: MicroLMs

| Notebook | Params | Dim | Layers | FF | Heads | Window | Batch | Chars | Tiempo |
|----------|--------|-----|--------|-----|-------|--------|-------|-------|--------|
| 24_v2_andes2.8M_5Mchars | 2.8M | 128 | 4 | 128 | 4 | 32 | 128 | 5M | ~15 min |
| 24_v3_andes2.8M_20Mchars | 2.8M | 128 | 4 | 128 | 4 | 32 | 128 | 20M | ~1 h |
| 24_v4_andes2.8M_20Mchars_mixedFP16 | 2.8M | 128 | 4 | 128 | 4 | 32 | 128 | 20M | ppl 67.4 (float32; fp16 daba NaN) |
| **26_ezeiza9.1M_50Mchars** | **9.1M** | **320** | **6** | **640** | **8** | **64** | **64** | **50M** | **~3 h/epoch** |
| 26_v3_ezeiza6M_50Mchars | ~6.2M | 320 | 6 | 640 | 8 | 64 | 64 | 50M | — |
| **27_florianopolis6M_200Mchars** (BPE bytes, vocab 8192) | **~6.0M** | **320** | **6** | **640** | **8** | **256** | **64** | **200M** | — |
### Fase 2: Florianópolis (BPE a nivel de bytes, vocab 8192, contexto 256)

Primer salto a subpalabras: ya no hay `<unk>` y la métrica pasa a bits por byte. **v5 es el último Florianópolis**: cierra la familia en el tamaño que el roadmap original le daba a Biscay.

| Versión | Notebook | Params | Dim | Layers | FF | Heads | Batch | Chars | Resultado |
|---------|----------|--------|-----|--------|-----|-------|-------|-------|-----------|
| v1 | 27_florianopolis6Mparams_200Mchars | ~6.0M | 320 | 6 | 640 | 8 | 64 | 200M | 1.311 bits/byte (test) |
| v2 | 27_v2_florianopolis9Mparams_200Mchars | ~13.2M | 448 | 6 | 1344 | 8 | 64 | 200M × 15 epochs | 1.254 bits/byte (test) |
| v3 | 27_v3_florianopolis9Mparams_400Mchars | ~8.9M | 360 | 6 | 1080 | 8 | 64 | 400M | 1.306 bits/byte (test) · ~35 min/epoch |
| v4 | 27_v4_florianopolis11Mparams_518Mchars | ~10.7M | 360 | 6 | 1080 | 8 | 64 | 518M × 7 epochs | **1.201 bits/byte** (test) · sin softmax bottleneck, AdamW, sin dropout |
| **v5** | 27_v5_florianopolis20Mparams_518Mchars | **~19.8M** | **448** | **8** | **1344** | **8** | 64 | 518M × 4 epochs | **1.183 bits/byte** (test) · BLiMP 69.0% · LAMBADA 9.1% · Chinchilla (~24 tokens/param), bf16 |

### Fase 3: SLMs (en curso)

Mismo esqueleto que Florianópolis v5 (BPE 8192, contexto 256, pre-norm, tabla de embedding a dim completa, weight tying, AdamW, coseno, bf16), escalando hacia el Transformer Base. Solo inglés. Tokens según Chinchilla (~20 por parámetro); WikiText-103 da ~120M tokens por epoch, así que desde Biscay v1 se suma **FineWeb-Edu** al train (mezclado al azar a nivel de ventana). La validación sigue siendo el último 10% de WikiText-103: el bits/byte se compara directo con Florianópolis.

| Modelo | Notebook | Params | Dim | Layers | FF | Heads | Window | Batch | Datos de train | Tokens (Chinchilla) | Estado |
|--------|----------|--------|-----|--------|-----|-------|--------|-------|----------------|---------------------|--------|
| **Biscay v1** | 30_biscay38Mparams_wiki_fineweb | **~38M** | **640** | **8** | **1920** | **10** | 256 | 32 | WikiText-103 (90%) + ~1.2B chars de FineWeb-Edu ≈ 385M tokens/epoch × 2 | ~770M (~20/param) | en entrenamiento |
| **Biscay v2** | 31_biscay_v2_38Mparams_annealing | ~38M | 640 | 8 | 1920 | 10 | 256 | 32 | mismos datos que Biscay v1 (Wiki ×2 + ~2.4B chars de FineWeb-Edu ×1), 1 epoch con *annealing* de WikiText al final | ~867M | entrenado: 1.196 bits/byte en WikiText test, FineWeb 1.228, BLiMP 72.9%, LAMBADA 14.1% |
| **Biscay v3** | 35_biscay_v3_38Mparams_rope_rmsnorm_swiglu | ~38M | 640 | 8 | 1280 (SwiGLU) | 10 | 256 | 32 | mismos datos que Biscay v2 | ~867M | entrenado: 1.117 bits/byte en WikiText test, BLiMP 76.0%, LAMBADA 16.2%, sentido común 45.8% |
| Schiphol v1 | 34_schiphol63Mparams | ~63M | 768 | 8 | 3072 | 12 | 256 | 16 | WikiText-103 + más FineWeb-Edu | ~1.3B | fallido: loss estancada en ~6,0 (LR y warmup muy agresivos) |
| **Schiphol v2** | 37_schiphol_v2_38Mparams_moe | ~176M totales, **~38M activos** | 640 | 8 | 8 expertos × 1280 (SwiGLU, top-1) | 10 | 256 | 32 | mismos datos que Biscay v3 | ~867M | entrenado: **1.070 bits/byte** en WikiText test, BLiMP 77.0%, LAMBADA 16.2%, sentido común 47.4% (mismo cómputo activo que Biscay v3) |

Ideas para una familia futura (no aplicadas en ningún modelo):

- **Atención con W_Q, W_K y W_V juntas** en una sola `Dense(3d)`: una multiplicación en vez de tres, con los mismos parámetros y el mismo resultado. La atención se escribió a mano porque RoPE rota Q y K entre la proyección y QKᵀ, y `layers.MultiHeadAttention` no deja intervenir ese paso; la versión de Keras no es más rápida (tampoco usa atención fusionada).

Pendiente para el benchmark (notebook 29): sumar modelos reales de referencia (Pythia-31M/70M, GPT-2 small) con las mismas pruebas. Un modelo bilingüe (español) iría aparte, con vocab ~16k y un benchmark en español.

**Sentido común (web):** promedio de HellaSwag, PIQA, ARC-Easy y SciQ, cada uno normalizado por su azar antes de promediar:

```
normalizado = (acierto − azar) / (1 − azar)        azar = 1 / n.º de opciones
sentido común = promedio de los 4 normalizados     0% = azar, 100% = todo bien
```

Azar: HellaSwag, ARC-Easy y SciQ 25% (4 opciones), PIQA 50% (2 opciones). Sin normalizar, 50% en un examen de 4 opciones (muy bueno) y 50% en uno de 2 (azar) pesaban igual. Es la fórmula del [Open LLM Leaderboard v2](https://huggingface.co/docs/leaderboards/open_llm_leaderboard/normalization), salvo que no recortamos a 0 los puntajes bajo el azar (en modelos chicos eso inflaría el promedio con ruido). Se calcula en `web/site/benchmarks.js` a partir de los cuatro puntajes de `benchmarks.json`; el `commonsense` que guarda el notebook 29 es el promedio crudo, sin normalizar.

### Depth Delusion (arXiv 2601.20994, Ene 2026)

Paper clave: "The Depth Delusion: Why Transformers Should Be Wider, Not Deeper".

**Hallazgos:**
- Width escala 2.8× más rápido que depth: D* ∝ C^0.12, W* ∝ C^0.34
- Critical depth: D_crit ∝ W^0.44. Pasado ese punto, más capas empeora el loss
- A escala 7B: 32L×4096W (6.92B) supera a 64L×2816W (7.08B) por 0.12 nats

**Implicación práctica:** para un presupuesto de parámetros fijo, priorizar width sobre depth. Ezeiza se diseñó con esta filosofía: 6 layers + 320 dim en vez de 8 layers + 256 dim.

## Literatura

### Usada en los notebooks

| Paper | Dónde se usa |
|-------|--------------|
| Mikolov et al. 2013, *Efficient Estimation of Word Representations in Vector Space* / *Distributed Representations of Words and Phrases* (word2vec) | 11–17, `myWord2Vec/` |
| Bahdanau, Cho & Bengio 2015, *Neural Machine Translation by Jointly Learning to Align and Translate* | 20 (RNN + attention) |
| Pascanu, Mikolov & Bengio 2013, *On the difficulty of training recurrent neural networks* | 19 en adelante (gradient clipping, `clipnorm`) |
| Vaswani et al. 2017, *Attention Is All You Need* | 21+ (self-attention, encoding posicional sinusoidal, meta del roadmap) |
| Ba, Kiros & Hinton 2016, *Layer Normalization* | 22+ |
| Xiong et al. 2020, *On Layer Normalization in the Transformer Architecture* | 24_v2+ (pre-norm destraba profundidad) |
| Kingma & Ba 2015, *Adam* · Loshchilov & Hutter 2019, *Decoupled Weight Decay Regularization* (AdamW) | Adam en todos; AdamW en Florianópolis v4/v5 |
| Loshchilov & Hutter 2017, *SGDR* (decaimiento coseno) · Goyal et al. 2017 (warmup lineal) | 26_v3+ |
| Press & Wolf 2017, *Using the Output Embedding to Improve Language Models* · Inan et al. 2017 (weight tying) | 26_v3+ |
| Yang et al. 2018, *Breaking the Softmax Bottleneck* · Godey et al. 2024, *Why do small language models underperform?* (arXiv:2404.07647) | Florianópolis v4 (quitar el cuello de 128 dims; explica el salto en LAMBADA) |
| Sennrich, Haddow & Birch 2016, *Neural Machine Translation of Rare Words with Subword Units* (BPE) · Radford et al. 2019, *GPT-2* (BPE a nivel de bytes) | 27 (Florianópolis) |
| Merity et al. 2017, *Pointer Sentinel Mixture Models* (WikiText-103) | datos de 15_v3+ |
| Kaplan et al. 2020, *Scaling Laws for Neural Language Models* | Florianópolis v5 (LR automático, N sin embedding) |
| Hoffmann et al. 2022, *Training Compute-Optimal Large Language Models* (Chinchilla, ~20 tokens/param) | Florianópolis v5 (tamaño óptimo para el cómputo de v4) |
| Muennighoff et al. 2023, *Scaling Data-Constrained Language Models* (arXiv:2305.16264) | Florianópolis v5 (hasta ~4 epochs ≈ datos nuevos) |
| Micikevicius et al. 2018, *Mixed Precision Training* · Kalamkar et al. 2019, *A Study of BFLOAT16 for Deep Learning Training* | 24_v4 (fp16 → NaN, rehecho en float32), Florianópolis v5 (bf16) |
| Liu, Bauer & Manning 2025, *Drop Dropout on Single-Epoch Language Model Pretraining* | Florianópolis v4/v5 (`DROPOUT = 0`) |
| Paperno et al. 2016, *The LAMBADA dataset* · Warstadt et al. 2020, *BLiMP* | benchmarks (28/29) |
| *The Depth Delusion* (arXiv:2601.20994, 2026) | diseño de Ezeiza (ancho > profundidad) |

### Para leer después (régimen chico y con pocos datos)

- *Pre-training under infinite compute* (arXiv:2509.14786, 2025): con 200M tokens fijos, combinar más epochs, regularización fuerte, más parámetros y ensembles llega al mismo loss con ~5× menos datos. Muy cercano a nuestro caso (~250M tokens).
- *Prescriptive Scaling Laws for Data Constrained Training* (arXiv:2605.01640, 2026): Chinchilla con penalización por repetir datos; sirve para decidir epochs vs. parámetros.
- *Architectural Trade-offs in Small Language Models Under Compute Constraints* (arXiv:2512.20877, 2025): técnicas que funcionan en modelos grandes no siempre se transfieren a modelos chicos (consistente con descartar RoPE/SwiGLU/RMSNorm en v5).
- *IMU-1* (arXiv:2602.02522, 2026) y *L20-Edu-135M* (arXiv:2606.22189, 2026): recetas de entrenamiento eficiente para modelos de 100–400M en una GPU.
