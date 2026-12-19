"""Entrena el generador G01 (sin redes) con MNIST y lo exporta a site/image/g01.json para la web.

Mismo modelo que notebooks/image/G01_generar_sin_redes.ipynb:
- p: probabilidad de que cada píxel esté encendido (píxeles independientes).
- PCA de k componentes + una gaussiana por dígito en ese espacio (media y Cholesky de la covarianza).
En la web: z = media + L·ruido  →  imagen = z·W + mu.

Se corre a mano y el JSON se commitea (no usa GitHub Actions).
Uso: python web/export_image.py   (FAKE_MNIST=1 usa datos al azar, solo para probar el script)
"""
import json, os
import numpy as np

K = 30
OUT = os.path.join(os.path.dirname(__file__), 'site', 'image', 'g01.json')

if os.environ.get('FAKE_MNIST'):
    rng = np.random.default_rng(0)
    x, y = rng.integers(0, 256, (2000, 28, 28)), rng.integers(0, 10, 2000)
else:
    # mismo cargador que el notebook G01 (espejo fgnt/mnist en GitHub, verificado con MD5)
    import gzip, hashlib, urllib.request
    URL = 'https://raw.githubusercontent.com/fgnt/mnist/master/'
    MD5 = {'train-images-idx3-ubyte.gz': 'f68b3c2dcbeaaa9fbdd348bbdeb94873',
           'train-labels-idx1-ubyte.gz': 'd53e105ee54ea40749a09fcbcd1e9432'}
    DATA = os.path.join(os.path.dirname(__file__), '..', 'notebooks', 'image', 'data', 'mnist')
    def leer(nombre):
        path = os.path.join(DATA, nombre)
        if not os.path.exists(path):
            os.makedirs(DATA, exist_ok=True)
            urllib.request.urlretrieve(URL + nombre, path)
        raw = open(path, 'rb').read()
        assert hashlib.md5(raw).hexdigest() == MD5[nombre], nombre
        return np.frombuffer(gzip.decompress(raw), np.uint8, offset=16 if 'images' in nombre else 8)
    x, y = leer('train-images-idx3-ubyte.gz').reshape(-1, 28, 28), leer('train-labels-idx1-ubyte.gz')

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

r = lambda a: np.round(np.asarray(a), 4).tolist()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump({'k': K, 'n_train': int(len(X)), 'p': r(p), 'mu': r(mu), 'W': r(W),
           'clases': [{'media': r(c['media']), 'L': r(c['L'])} for c in clases]},
          open(OUT, 'w'), separators=(',', ':'))
print(f'G01 → {OUT} ({os.path.getsize(OUT) / 1e6:.2f} MB, {len(X)} imágenes)')
