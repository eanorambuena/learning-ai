"""Exporta los mejores modelos (Andes, Ezeiza, Florianópolis, Biscay, Schiphol) a TF.js.

Uso:  python web/export_models.py [--out web/site/models] [--only ezeiza_v4 florianopolis]
Requiere: tensorflow y tensorflowjs (solo se usa su converter).

Para cada modelo:
  1. arma la arquitectura (igual a los notebooks 24_v4, 26_v4, 27 y 28) y carga los pesos *_noopt;
  2. lo guarda como SavedModel con una firma `ids -> logits del último token`;
  3. llama a tensorflowjs_converter (graph model, pesos en float16 para pesar la mitad);
  4. copia el vocabulario (palabras) o el tokenizer.json (BPE) al lado.
"""
import argparse, hashlib, json, os, pathlib, shutil, subprocess, sys, tempfile

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')   # CPU: no molestar a la GPU
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

ROOT = pathlib.Path(__file__).resolve().parent.parent
CKPT = ROOT / 'notebooks' / 'nlp' / 'checkpoints'
W2V = ROOT / 'notebooks' / 'myWord2Vec' / 'v4'


# ---------- arquitectura ----------
def positional_encoding(seq_len, d_model):
    pos = np.arange(seq_len)[:, np.newaxis]
    i = np.arange(d_model)[np.newaxis, :]
    angles = pos / np.power(10000, (2 * (i // 2)) / np.float32(d_model))
    pe = np.zeros_like(angles)
    pe[:, 0::2] = np.sin(angles[:, 0::2])
    pe[:, 1::2] = np.cos(angles[:, 1::2])
    return tf.cast(pe[np.newaxis, :, :], tf.float32)


class CausalSelfAttention(layers.Layer):
    def __init__(self, embed_dim, num_heads=4, dropout_rate=0.1):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, embed_dim // num_heads
        self.Wq = layers.Dense(embed_dim, use_bias=False)
        self.Wk = layers.Dense(embed_dim, use_bias=False)
        self.Wv = layers.Dense(embed_dim, use_bias=False)
        self.Wo = layers.Dense(embed_dim, use_bias=False)
        self.dropout = layers.Dropout(dropout_rate)

    def call(self, x):
        B, T = tf.shape(x)[0], tf.shape(x)[1]
        def heads(t): return tf.transpose(tf.reshape(t, (B, T, self.num_heads, self.head_dim)), [0, 2, 1, 3])
        Q, K, V = heads(self.Wq(x)), heads(self.Wk(x)), heads(self.Wv(x))
        scores = tf.matmul(Q, K, transpose_b=True) / tf.sqrt(tf.cast(self.head_dim, tf.float32))
        mask = tf.reshape(tf.linalg.band_part(tf.ones((T, T)), -1, 0), (1, 1, T, T))
        # Igual que `scores * mask + (1 - mask) * -1e9` del entrenamiento, pero con tf.where:
        # en float16, -1e9 pasa a -inf y 0 * -inf = NaN. Con where no se multiplica.
        scores = tf.where(mask > 0, scores, -1e9)
        att = self.dropout(tf.nn.softmax(scores, axis=-1))
        ctx = tf.reshape(tf.transpose(tf.matmul(att, V), [0, 2, 1, 3]), (B, T, self.num_heads * self.head_dim))
        return self.Wo(ctx)


class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads=4, ff_dim=128, dropout_rate=0.1, post_norm=False):
        super().__init__()
        self.post_norm = post_norm
        self.attention = CausalSelfAttention(embed_dim, num_heads, dropout_rate)
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.ffn = keras.Sequential([layers.Dense(ff_dim, activation='relu'), layers.Dense(embed_dim), layers.Dropout(dropout_rate)])

    def call(self, x):
        if self.post_norm:   # Santiago v5 (23_v3): Add & Norm después de cada subcapa
            x = self.norm1(x + self.attention(x))
            return self.norm2(x + self.ffn(x))
        x = x + self.attention(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class TiedOutput(layers.Layer):
    def __init__(self, embedding_layer, vocab_size, **kwargs):
        super().__init__(**kwargs)
        self.embedding, self.vocab_size = embedding_layer, vocab_size

    def build(self, input_shape):
        self.bias = self.add_weight(shape=(self.vocab_size,), initializer='zeros', name='bias')

    def call(self, x):
        logits = tf.matmul(x, self.embedding.embeddings, transpose_b=True)
        return logits * (1.0 / np.sqrt(self.embedding.output_dim)) + self.bias


class MiniTransformer(keras.Model):
    # full_emb=True (Florianópolis v4+): tabla a dim completa, sin proj/out_proj, escala √d y LayerNorm final
    def __init__(self, embedding_layer, vocab_size, embed_dim, seq_len, num_heads, num_layers, ff_dim, name,
                 full_emb=False):
        super().__init__(name=name)
        self.seq_len = seq_len
        self.embed_dim = embed_dim
        self.full_emb = full_emb
        self.embedding = embedding_layer
        if not full_emb:
            self.proj = layers.Dense(embed_dim)
        self.pos_encoding = positional_encoding(seq_len, embed_dim)
        self.emb_dropout = layers.Dropout(0.1)
        self.blocks = [TransformerBlock(embed_dim, num_heads, ff_dim) for _ in range(num_layers)]
        if full_emb:
            self.final_norm = layers.LayerNormalization(epsilon=1e-6)
        else:
            self.out_proj = layers.Dense(embedding_layer.output_dim, use_bias=False)
        self.out = TiedOutput(embedding_layer, vocab_size)

    def call(self, inputs):
        x = self.embedding(inputs)
        x = x * tf.sqrt(tf.cast(self.embed_dim, x.dtype)) if self.full_emb else self.proj(x)
        x = self.emb_dropout(x + self.pos_encoding[:, :tf.shape(x)[1], :])
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x) if self.full_emb else self.out_proj(x)
        return tf.cast(self.out(x), tf.float32)


class SantiagoTransformer(keras.Model):
    def __init__(self, vocab_size, embed_dim=128, seq_len=32, num_heads=4, num_layers=4, ff_dim=128, post_norm=False):
        super().__init__(name='santiago')
        self.seq_len = seq_len
        self.embedding = layers.Embedding(vocab_size, embed_dim)
        self.pos_encoding = positional_encoding(seq_len, embed_dim)
        self.blocks = [TransformerBlock(embed_dim, num_heads, ff_dim, post_norm=post_norm) for _ in range(num_layers)]
        self.out = layers.Dense(vocab_size)

    def call(self, inputs):
        x = self.embedding(inputs) + self.pos_encoding
        for block in self.blocks:
            x = block(x)
        return self.out(x)


def fetch_release(d, stem):
    """Pesos que no van al repo (desde Schiphol v2): se bajan del release weights-<modelo> con gh
    (en CI, con GH_TOKEN). Solo si no hay ningún archivo local."""
    if d.exists() and any(d.glob(f'{stem}_noopt.*')):
        return
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(['gh', 'release', 'download', f'weights-{d.name}', '-p', f'{stem}_noopt.part*.h5', '-D', str(d),
                    '--skip-existing'], check=False)


def pick(d, stem):
    if stem == f'{d.name}_best':
        fetch_release(d, stem)
    for f in [d / f'{stem}_noopt.weights.h5', d / f'{stem}.weights.h5']:
        if f.exists():
            return f
    parts = sorted(d.glob(f'{stem}_noopt.part*.h5'), key=lambda q: int(q.name.split('.part')[1].split('.')[0]))
    if parts:   # pesos partidos en shards < 50 MB (Biscay v1): se unen en un .h5 temporal
        import h5py
        out = pathlib.Path(tempfile.gettempdir()) / f'{stem}_merged.weights.h5'
        with h5py.File(out, 'w') as g:
            for q in parts:
                with h5py.File(q, 'r') as f:
                    g.attrs.update(dict(f.attrs))
                    def visit(n, o):
                        if isinstance(o, h5py.Dataset): g.create_dataset(n, data=o[()])
                        elif o.attrs: g.require_group(n).attrs.update(dict(o.attrs))
                    f.visititems(visit)
        return out
    return None


def build_mini(vocab_size, window, name, weights, emb_dim=128, embed_dim=320, heads=8, n_layers=6, ff=640,
               full_emb=False):
    if full_emb:
        emb_dim = embed_dim
    m = MiniTransformer(layers.Embedding(vocab_size, emb_dim), vocab_size, embed_dim, window, heads, n_layers, ff, name,
                        full_emb=full_emb)
    m(np.zeros((1, window), dtype=np.int32))
    m.load_weights(str(weights))
    return m


def build_santiago(vocab_size, weights, **kw):
    m = SantiagoTransformer(vocab_size, **kw)
    m(np.zeros((1, 32), dtype=np.int32))
    m.load_weights(str(weights))
    return m


def build_from_notebook(notebook, d, weights):
    """Arquitecturas nuevas (Biscay v3: RoPE, RMSNorm, SwiGLU; Schiphol v2: + MoE): ejecuta las celdas de
    hiperparámetros, `pos_encoding` y `model` del propio notebook, así la web usa exactamente su código (igual que
    `nb_model` del notebook 29). En float32: no se ejecuta su celda de precisión mixta."""
    cs = json.loads((ROOT / 'notebooks' / 'nlp' / notebook).read_text(encoding='utf-8'))['cells']
    code = {c.get('id'): ''.join(c['source']) for c in cs}
    par = next(''.join(c['source']) for c in cs if 'parameters' in (c['metadata'].get('tags') or []))
    vs = len(json.load(open(CKPT / d / 'tokenizer.json', encoding='utf-8'))['model']['vocab'])
    g = dict(np=np, tf=tf, keras=keras, layers=layers, os=os)
    exec(par, g)
    g.update(VOCAB_SIZE=vs, embedding_layer=layers.Embedding(vs, g['TOKEN_EMB_DIM'], name='bpe_embedding'))
    exec(code['pos_encoding'], g)
    exec(code['model'], g)   # construye `model` (y lo llama una vez)
    if 'MoESwiGLU' in g:
        g['MoESwiGLU'].call = moe_call_matmul
    m = g['model']
    m.load_weights(str(weights))
    return m


def moe_call_matmul(self, x, training=False):
    """MoESwiGLU.call del notebook 37 con matmul por lotes en vez de tf.einsum, solo para exportar a la web.

    Misma cuenta y mismos pesos. TF.js resuelve einsum multiplicando los dos tensores expandidos a TODAS las
    dimensiones y recién después suma: 'btec,btd->becd' con T = C = 256, E = 8, d = 640 crea un intermedio de
    1·256·8·256·640 floats = 1.3 GB, y el navegador falla al precargar. Con matmul el más grande es (E, C, ff).
    En evaluación C = T (ningún token se descarta), igual que el original. Sin las pérdidas auxiliares (solo
    sirven para entrenar). Solo inferencia: la capacidad de expertos C del entrenamiento no aplica."""
    E, d = self.num_experts, self.embed_dim
    B, T = tf.shape(x)[0], tf.shape(x)[1]
    probs = tf.nn.softmax(self.router(tf.cast(x, tf.float32)), axis=-1)
    expert = tf.argmax(probs, axis=-1, output_type=tf.int32)
    gate = tf.reduce_max(probs, axis=-1)
    mask = tf.one_hot(expert, E, dtype=tf.float32)
    C = T   # evaluación: ningún token se descarta
    pos = (tf.cumsum(mask, axis=1) - 1.0) * mask
    keep = mask * tf.cast(pos < tf.cast(C, tf.float32), tf.float32)
    slot = tf.one_hot(tf.cast(tf.reduce_sum(pos * keep, -1), tf.int32), C, dtype=tf.float32)
    dispatch = tf.reshape(keep[..., None] * slot[:, :, None, :], (B, T, E * C))   # (B, T, E·C) 0/1
    combine = dispatch * gate[..., None]

    cd = self.compute_dtype
    xin = tf.matmul(tf.cast(dispatch, cd), tf.cast(x, cd), transpose_a=True)        # (B, E·C, d) = einsum btec,btd->becd
    xin = tf.reshape(tf.transpose(tf.reshape(xin, (B, E, C, d)), [1, 0, 2, 3]), (E, B * C, d))   # (E, B·C, d)
    h = tf.nn.silu(tf.matmul(xin, tf.cast(self.w1, cd))) * tf.matmul(xin, tf.cast(self.w3, cd))  # (E, B·C, f)
    out = tf.matmul(h, tf.cast(self.w2, cd))                                          # (E, B·C, d)
    out = tf.reshape(tf.transpose(tf.reshape(out, (E, B, C, d)), [1, 0, 2, 3]), (B, E * C, d))   # (B, E·C, d)
    return tf.matmul(tf.cast(combine, cd), out)                                       # (B, T, d) = einsum btec,becd->btd


# ---------- qué se exporta ----------
def word_vocab():
    v = np.load(W2V / 'text_vocab.npy', allow_pickle=True).item()
    n = np.load(W2V / 'target_embeddings.npy', mmap_mode='r').shape[0]
    words = [''] * n
    for w, i in v.items():
        words[int(i)] = w
    return words   # id -> palabra (Ezeiza agrega <unk> = id n)


def specs():
    out = []
    words = word_vocab()
    n = len(words)

    w = ROOT / 'notebooks' / 'nlp' / '23_v3_final.weights.h5'   # Santiago v5 (23_v3): post-norm, 3 capas
    if w.exists():
        out.append(dict(id='santiago', title='Santiago v5', role='Haiku', tokens='words', window=32,
                        fixed_window=True, unk=None, vocab=words,
                        make=lambda w=w: build_santiago(n, w, num_layers=3, post_norm=True)))

    w = CKPT / '24_v4' / '24_v4_best.weights.h5'   # 24_v4 en float32 (ppl 67)
    if w.exists():
        out.append(dict(id='andes', title='Andes v4', role='Haiku', tokens='words', window=32,
                        fixed_window=True, unk=None, vocab=words,
                        make=lambda w=w: build_santiago(n, w)))

    w = pick(CKPT / 'ezeiza_v4', 'ezeiza_v4_best')
    if w:
        out.append(dict(id='ezeiza_v4', title='Ezeiza v4', role='Sonnet', tokens='words', window=256,
                        fixed_window=False, unk=n, vocab=words + ['<unk>'],
                        make=lambda w=w: build_mini(n + 1, 256, 'ezeiza_v4', w)))

    for d, title, kw in [('florianopolis', 'Florianópolis v1', {}),
                         ('florianopolis_v2', 'Florianópolis v2', dict(embed_dim=448, ff=1344)),
                         ('florianopolis_v3', 'Florianópolis v3', dict(embed_dim=360, ff=1080)),
                         ('florianopolis_v4', 'Florianópolis v4', dict(embed_dim=360, ff=1080, full_emb=True)),
                         ('florianopolis_v5', 'Florianópolis v5', dict(embed_dim=448, ff=1344, n_layers=8, full_emb=True)),
                         ('florianopolis_v5_es', 'Florianópolis v5-ES', dict(embed_dim=448, ff=1344, n_layers=8, full_emb=True)),
                         ('biscay', 'Biscay v1', dict(embed_dim=640, ff=1920, heads=10, n_layers=8, full_emb=True)),
                         ('biscay_v2_ann70', 'Biscay v2', dict(embed_dim=640, ff=1920, heads=10, n_layers=8, full_emb=True))]:
        w = pick(CKPT / d, f'{d}_best')
        tok = CKPT / d / 'tokenizer.json'
        if w and tok.exists():
            vs = len(json.load(open(tok, encoding='utf-8'))['model']['vocab'])
            out.append(dict(id=d, title=title, role='Opus', tokens='bpe', window=256, fixed_window=False,
                            unk=None, tokenizer=tok,
                            make=lambda w=w, vs=vs, d=d, kw=kw: build_mini(vs, 256, d, w, **kw)))
    for d, title, notebook in [('schiphol_v2', 'Schiphol v2', '37_schiphol_v2_38Mparams_moe.ipynb')]:
        w = pick(CKPT / d, f'{d}_best')
        tok = CKPT / d / 'tokenizer.json'
        if w and tok.exists():
            out.append(dict(id=d, title=title, role='Opus', tokens='bpe', window=256, fixed_window=False,
                            unk=None, tokenizer=tok,
                            make=lambda w=w, d=d, notebook=notebook: build_from_notebook(notebook, d, w)))
    return out


def export(spec, out_dir, quantize=True):
    model = spec['make']()
    params = model.count_params()
    print(f"== {spec['id']}: {params:,} params", flush=True)
    W = spec['window']

    # Forma fija (1, W): con forma dinámica, TF.js daba otros logits. Los ids van alineados a la
    # izquierda y rellenos con 0 a la derecha; la máscara causal hace que el relleno no influya.
    # `n` = cuántos ids reales hay, y se devuelven los logits de la posición n-1.
    # (Andes se entrenó con relleno a la izquierda: la web le pasa la ventana llena y n = W.)
    class Wrapper(tf.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        @tf.function(input_signature=[tf.TensorSpec((1, W), tf.int32, name='ids'),
                                      tf.TensorSpec((), tf.int32, name='n')])
        def serve(self, ids, n):
            return {'logits': self.m(ids, training=False)[:, n - 1, :]}

    wrapper = Wrapper(model)
    check = np.zeros((1, W), np.int32)
    check[0, :32] = np.arange(1, 33)
    ref = wrapper.serve(tf.constant(check), tf.constant(32))['logits'].numpy()[0]
    plain = model(check[:, :32], training=False)[0, -1].numpy() if not spec['fixed_window'] else ref
    gap = np.abs(ref - plain).max()
    print(f'   max |padded - sin padding| = {gap:.2e}', flush=True)
    # el relleno a la derecha no debe cambiar los logits (máscara causal): si cambia, la web daría otro texto
    assert np.allclose(ref, plain, atol=1e-3), f"{spec['id']}: el relleno cambia los logits ({gap:.2e})"

    dst = out_dir / spec['id']
    shutil.rmtree(dst, ignore_errors=True)
    with tempfile.TemporaryDirectory() as tmp:
        tf.saved_model.save(wrapper, tmp, signatures={'serving_default': wrapper.serve})
        cmd = [sys.executable, str(pathlib.Path(__file__).with_name('tfjs_convert.py')),
               '--input_format=tf_saved_model', '--output_format=tfjs_graph_model',
               '--signature_name=serving_default', '--saved_model_tags=serve']
        if quantize:
            cmd.append('--quantize_float16=*')
        subprocess.run(cmd + [tmp, str(dst)], check=True)

    if spec['tokens'] == 'words':
        json.dump(spec['vocab'], open(dst / 'vocab.json', 'w', encoding='utf-8'), ensure_ascii=False)
    else:
        shutil.copy(spec['tokenizer'], dst / 'tokenizer.json')
    meta = {k: spec[k] for k in ['id', 'title', 'role', 'tokens', 'window', 'fixed_window', 'unk']}
    meta['params'] = params
    # logits de referencia para ids 1..32: la web puede comparar y verificar la conversión
    meta['check'] = {'ids': list(range(1, 33)), 'top5': [int(i) for i in np.argsort(ref)[-5:][::-1]]}
    # el converter escribe las claves de model.json en orden distinto en cada corrida (mismo contenido):
    # se reescribe ordenado para que salga idéntico byte a byte y su hash no cambie entre deploys
    mj = dst / 'model.json'
    mj.write_text(json.dumps(json.loads(mj.read_text(encoding='utf-8')), sort_keys=True, separators=(',', ':')), encoding='utf-8')
    # SHA-256 de cada archivo: la web guarda cada uno con su hash y no lo vuelve a bajar mientras no cambie,
    # aunque haya deploys nuevos (no depende de fechas ni ETags del servidor)
    meta['files'] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(dst.iterdir()) if f.is_file()}
    return meta


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'web' / 'site' / 'models'))
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--no-quantize', action='store_true')
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    metas = [export(s, out, not a.no_quantize) for s in specs() if not a.only or s['id'] in a.only]
    json.dump(metas, open(out / 'models.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('OK ->', out, [m['id'] for m in metas])
