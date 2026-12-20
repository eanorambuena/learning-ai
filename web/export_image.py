"""Entrena los generadores de imágenes con MNIST y los exporta a site/image/ para la web.

G01 (sin redes), mismo modelo que notebooks/image/G01_generar_sin_redes.ipynb → site/image/g01.json:
- p: probabilidad de que cada píxel esté encendido (píxeles independientes).
- PCA de k componentes + una gaussiana por dígito en ese espacio (media y Cholesky de la covarianza).
En la web: z = media + L·ruido  →  imagen = z·W + mu.

G02 (autoencoders), los mismos modelos y semillas de notebooks/image/G02_autoencoder.ipynb, lineal y con ReLU:
- site/image/g02_k30.json: los dos con k = 30 (codificador y decodificador) y 60 dígitos del test de ejemplo.
  En la web: dibujas un dígito → cada modelo lo comprime y lo reconstruye, igual que se prueban los de lenguaje.
- site/image/g02.json: los dos con k = 2 y 2000 códigos del test, para el mapa del latente.
Pesos: matrices grandes en int8 (una escala por neurona de salida) y base64, las chicas en float. Todo se evalúa en JS (sin TF.js).

Se corre a mano y los JSON se commitean (no usa GitHub Actions). G02 necesita Keras.
Uso: python web/export_image.py [g01] [g02]   (sin argumentos, los dos; FAKE_MNIST=1 usa datos al azar, solo para probar el script)
"""
import base64, json, os, sys
import numpy as np

K = 30
SITE = os.path.join(os.path.dirname(__file__), 'site', 'image')
r = lambda a, d=4: np.round(np.asarray(a, dtype=np.float64), d).tolist()


def cargar(test=False):
    if os.environ.get('FAKE_MNIST'):
        rng = np.random.default_rng(1 if test else 0)
        n = 500 if test else 2000
        return rng.integers(0, 256, (n, 28, 28)).astype(np.uint8), rng.integers(0, 10, n)
    # mismo cargador que los notebooks (espejo fgnt/mnist en GitHub, verificado con MD5)
    import gzip, hashlib, urllib.request
    URL = 'https://raw.githubusercontent.com/fgnt/mnist/master/'
    MD5 = {'train-images-idx3-ubyte.gz': 'f68b3c2dcbeaaa9fbdd348bbdeb94873',
           'train-labels-idx1-ubyte.gz': 'd53e105ee54ea40749a09fcbcd1e9432',
           't10k-images-idx3-ubyte.gz': '9fb629c4189551a2d022fa330f9573f3',
           't10k-labels-idx1-ubyte.gz': 'ec29112dd5afa0611ce80d1b7f02629c'}
    DATA = os.path.join(os.path.dirname(__file__), '..', 'notebooks', 'image', 'data', 'mnist')
    def leer(nombre):
        path = os.path.join(DATA, nombre)
        if not os.path.exists(path):
            os.makedirs(DATA, exist_ok=True)
            urllib.request.urlretrieve(URL + nombre, path)
        raw = open(path, 'rb').read()
        assert hashlib.md5(raw).hexdigest() == MD5[nombre], nombre
        return np.frombuffer(gzip.decompress(raw), np.uint8, offset=16 if 'images' in nombre else 8)
    pre = 't10k' if test else 'train'
    return leer(f'{pre}-images-idx3-ubyte.gz').reshape(-1, 28, 28), leer(f'{pre}-labels-idx1-ubyte.gz')


def g01():
    x, y = cargar()
    X = (x.reshape(len(x), -1) / 255.0).astype(np.float64)
    p = (X > 0.5).mean(axis=0)
    mu = X.mean(axis=0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    W = Vt[:K]
    Z = (X - mu) @ W.T

    clases = []
    for c in range(10):
        Zc = Z[y == c]
        cov = np.cov(Zc, rowvar=False) + 1e-6 * np.eye(K)
        clases.append({'media': Zc.mean(0), 'L': np.linalg.cholesky(cov)})

    out = os.path.join(SITE, 'g01.json')
    os.makedirs(SITE, exist_ok=True)
    json.dump({'k': K, 'n_train': int(len(X)), 'p': r(p), 'mu': r(mu), 'W': r(W),
               'clases': [{'media': r(c['media']), 'L': r(c['L'])} for c in clases]},
              open(out, 'w'), separators=(',', ':'))
    print(f'G01 → {out} ({os.path.getsize(out) / 1e6:.2f} MB, {len(X)} imágenes)')


def _capas(capas_np):
    """[(W (entradas, salidas), b, act)] → lista para el JSON. Las matrices grandes van en int8 (una escala por neurona
    de salida) y base64; las chicas en float, porque el latente del AE con ReLU llega a ±60 y ahí el error de int8 crece."""
    out = []
    for W, b, act in capas_np:
        c = {'n_in': int(W.shape[0]), 'n_out': int(W.shape[1]), 'act': act, 'b': r(b, 5)}
        if W.size > 20_000:
            escala = np.abs(W).max(axis=0) / 127 + 1e-12
            q = np.clip(np.round(W / escala), -127, 127).astype(np.int8)
            c.update(W=base64.b64encode(q.tobytes()).decode(), escala=r(escala, 8))
        else:
            c.update(W=r(W, 5))
        out.append(c)
    return out


def _forward(capas, x):
    """Lo mismo que hace image.js con las capas del JSON (para comprobar que la web da lo mismo)."""
    a = np.asarray(x, dtype=np.float64)
    for c in capas:
        W = (np.frombuffer(base64.b64decode(c['W']), np.int8).reshape(c['n_in'], c['n_out']) * np.array(c['escala'])
             if 'escala' in c else np.array(c['W']))
        a = a @ W + np.array(c['b'])
        a = np.maximum(a, 0) if c['act'] == 'relu' else 1 / (1 + np.exp(-a)) if c['act'] == 'sigmoide' else a
    return a


def _ae_lineal(Xc, k, epochs=20, lr=50.0, B=256):
    """El autoencoder lineal del notebook G02, sección 1 (mismo orden de sorteos con default_rng(0), mismo lr y batches)."""
    rng = np.random.default_rng(0)
    We = rng.normal(0, 0.01, (784, k)).astype(np.float32)
    Wd = rng.normal(0, 0.01, (k, 784)).astype(np.float32)
    for ep in range(epochs):
        orden = rng.permutation(len(Xc))
        for i in range(0, len(Xc), B):
            xb = Xc[orden[i:i + B]]
            z = xb @ We; xh = z @ Wd
            G = 2 * (xh - xb) / xb.size
            dWd = z.T @ G; dWe = xb.T @ (G @ Wd.T)
            paso = lr if ep < 15 else lr / 5
            Wd -= paso * dWd; We -= paso * dWe
    return We, Wd


def g02():
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    import keras
    from keras import layers
    x, _ = cargar()
    xt, yt = cargar(test=True)
    X = (x.reshape(len(x), -1) / 255.0).astype(np.float32)
    Xt = (xt.reshape(len(xt), -1) / 255.0).astype(np.float32)
    mu = X.mean(axis=0)
    mse = lambda a, b: round(float(np.mean((a - b) ** 2)), 5)

    def lineal(k):
        # x → z = (x − mu)·We  y  z → x̂ = z·Wd + mu, escrito como capas con sesgo (−mu·We y mu) para que la web use el mismo código
        We, Wd = _ae_lineal(X - mu, k)
        enc = _capas([(We, -mu @ We, 'lineal')])
        dec = _capas([(Wd, mu, 'lineal')])
        return enc, dec, mse((Xt - mu) @ We @ Wd + mu, Xt), int(We.size + Wd.size)   # sin recortar a [0, 1], como en el notebook

    def relu(k, epochs, oculta=(256, 128)):
        # el mismo reloj de arena con ReLU del notebook (latente lineal, salida sigmoide), semilla 0
        keras.utils.set_random_seed(0)
        enc = keras.Sequential([keras.Input((784,))] + [layers.Dense(n, activation='relu') for n in oculta] + [layers.Dense(k)])
        dec = keras.Sequential([keras.Input((k,))] + [layers.Dense(n, activation='relu') for n in oculta[::-1]]
                               + [layers.Dense(784, activation='sigmoid')])
        ae = keras.Sequential([enc, dec]); ae.compile(optimizer='adam', loss='mse')
        h = ae.fit(X, X, batch_size=256, epochs=epochs, validation_data=(Xt, Xt), verbose=0)
        act = lambda d: {'relu': 'relu', 'sigmoid': 'sigmoide'}.get(d.activation.__name__, 'lineal')
        c_enc = _capas([(*d.get_weights(), act(d)) for d in enc.layers])
        c_dec = _capas([(*d.get_weights(), act(d)) for d in dec.layers])
        dif = np.abs(_forward(c_dec, _forward(c_enc, Xt[:200])) - ae.predict(Xt[:200], verbose=0))
        print(f'  AE ReLU k={k}: web vs Keras, diferencia por píxel máx. {dif.max():.3f}, media {dif.mean():.5f}')
        return c_enc, c_dec, round(float(h.history['val_loss'][-1]), 5), int(ae.count_params())

    # k = 30: reconstruir lo que dibujas (sección 2 del notebook)
    modelos30 = {}
    for nombre, (enc, dec, m, n) in {'lineal': lineal(30), 'relu': relu(30, 20)}.items():
        modelos30[nombre] = {'k': 30, 'mse_test': m, 'params': n, 'enc': enc, 'dec': dec}
        print(f'G02 k=30 {nombre}: mse test {m} (web: {mse(_forward(dec, _forward(enc, Xt)), Xt)})')
    ej = np.random.default_rng(0).choice(len(Xt), size=60, replace=False)
    out = os.path.join(SITE, 'g02_k30.json')
    os.makedirs(SITE, exist_ok=True)
    json.dump({'n_train': int(len(X)), 'modelos': modelos30,
               'ejemplos': base64.b64encode(xt[ej].astype(np.uint8).tobytes()).decode(), 'etiquetas': yt[ej].astype(int).tolist()},
              open(out, 'w'), separators=(',', ':'))
    print(f'G02 → {out} ({os.path.getsize(out) / 1e6:.2f} MB)')

    # k = 2: el mapa del latente (sección 3), para los dos modelos
    idx = np.random.default_rng(0).choice(len(Xt), size=min(2000, len(Xt)), replace=False)
    modelos2 = {}
    for nombre, (enc, dec, m, n) in {'lineal': lineal(2), 'relu': relu(2, 30)}.items():
        Zt = _forward(enc, Xt)
        modelos2[nombre] = {'k': 2, 'mse_test': m, 'params': n, 'enc': enc, 'dec': dec,
                            'lo': r(Zt.min(axis=0), 2), 'hi': r(Zt.max(axis=0), 2), 'puntos': r(Zt[idx], 2)}
        print(f'G02 k=2 {nombre}: mse test {m}')
    out = os.path.join(SITE, 'g02.json')
    json.dump({'n_train': int(len(X)), 'digitos': yt[idx].astype(int).tolist(), 'modelos': modelos2},
              open(out, 'w'), separators=(',', ':'))
    print(f'G02 → {out} ({os.path.getsize(out) / 1e6:.2f} MB)')


if __name__ == '__main__':
    pedidos = sys.argv[1:] or ['g01', 'g02']
    for nombre in pedidos:
        {'g01': g01, 'g02': g02}[nombre]()
