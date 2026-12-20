"""Entrena los generadores de imágenes con MNIST y los exporta a site/image/ para la web.

G01 (sin redes), mismo modelo que notebooks/image/G01_generar_sin_redes.ipynb → site/image/g01.json:
- p: probabilidad de que cada píxel esté encendido (píxeles independientes).
- PCA de k componentes + una gaussiana por dígito en ese espacio (media y Cholesky de la covarianza).
En la web: z = media + L·ruido  →  imagen = z·W + mu.

G02 (autoencoder con ReLU, k = 2), mismo modelo y semilla que la sección 3 de
notebooks/image/G02_autoencoder.ipynb → site/image/g02.json:
- el decodificador 2 → 128 → 256 → 784; la capa grande en int8 (una escala por neurona de salida) y base64, las chicas en float,
- 2000 códigos del test (z y dígito) para dibujar el mapa del latente, y el rectángulo que ocupan.
En la web: elegir un punto del plano  →  decodificarlo en JS (sin TF.js).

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


def g02():
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    import keras
    from keras import layers
    x, _ = cargar()
    xt, yt = cargar(test=True)
    X = (x.reshape(len(x), -1) / 255.0).astype(np.float32)
    Xt = (xt.reshape(len(xt), -1) / 255.0).astype(np.float32)

    # mismo autoencoder que G02 (reloj de arena con ReLU, latente lineal, salida sigmoide), k = 2, semilla 0
    k, oculta = 2, (256, 128)
    keras.utils.set_random_seed(0)
    enc = keras.Sequential([keras.Input((784,))] + [layers.Dense(n, activation='relu') for n in oculta] + [layers.Dense(k)])
    dec = keras.Sequential([keras.Input((k,))] + [layers.Dense(n, activation='relu') for n in oculta[::-1]]
                           + [layers.Dense(784, activation='sigmoid')])
    ae = keras.Sequential([enc, dec])
    ae.compile(optimizer='adam', loss='mse')
    h = ae.fit(X, X, batch_size=256, epochs=30, validation_data=(Xt, Xt), verbose=0)

    capas = []
    for d in dec.layers:
        W, b = d.get_weights()                               # W: (entradas, salidas)
        capa = {'n_in': int(W.shape[0]), 'n_out': int(W.shape[1]), 'b': r(b, 5)}
        if W.size > 50_000:                                  # la capa grande (256 → 784) va en int8: 200 KB en vez de 800 KB
            escala = np.abs(W).max(axis=0) / 127 + 1e-12     # int8 simétrico, una escala por neurona de salida
            q = np.clip(np.round(W / escala), -127, 127).astype(np.int8)
            capa.update(W=base64.b64encode(q.tobytes()).decode(), escala=r(escala, 8))
        else:                                                # las chicas en float: el latente llega a ±60 y el error de int8 crece
            capa.update(W=r(W, 5))
        capas.append(capa)

    def pesos(c):
        if 'escala' not in c:
            return np.array(c['W'])
        return np.frombuffer(base64.b64decode(c['W']), np.int8).reshape(c['n_in'], c['n_out']) * np.array(c['escala'])

    # comprobar que el decodificador cuantizado da casi lo mismo que el de Keras
    Zt = enc.predict(Xt, verbose=0)
    a = Zt[:200]
    for c, d in zip(capas, dec.layers):
        a = a @ pesos(c) + np.array(c['b'])
        a = np.maximum(a, 0) if d.activation.__name__ == 'relu' else 1 / (1 + np.exp(-a))
    dif = np.abs(a - dec.predict(Zt[:200], verbose=0))
    print(f'G02: diferencia por píxel entre la versión web y Keras: máxima {dif.max():.4f}, media {dif.mean():.5f}')

    idx = np.random.default_rng(0).choice(len(Zt), size=min(2000, len(Zt)), replace=False)
    out = os.path.join(SITE, 'g02.json')
    os.makedirs(SITE, exist_ok=True)
    json.dump({'k': k, 'n_train': int(len(X)), 'mse_test': round(float(h.history['val_loss'][-1]), 5),
               'lo': r(Zt.min(axis=0), 2), 'hi': r(Zt.max(axis=0), 2),
               'puntos': r(Zt[idx], 2), 'digitos': yt[idx].astype(int).tolist(), 'capas': capas},
              open(out, 'w'), separators=(',', ':'))
    print(f'G02 → {out} ({os.path.getsize(out) / 1e6:.2f} MB, val mse {h.history["val_loss"][-1]:.5f})')


if __name__ == '__main__':
    pedidos = sys.argv[1:] or ['g01', 'g02']
    for nombre in pedidos:
        {'g01': g01, 'g02': g02}[nombre]()
