"""Entrena el generador G01 (sin redes) con MNIST y lo exporta a site/image/g01.json para la web.

Mismo modelo que notebooks/image/G01_generar_sin_redes.ipynb:
- p: probabilidad de que cada píxel esté encendido (píxeles independientes).
- PCA de k componentes + una gaussiana por dígito en ese espacio (media y Cholesky de la covarianza).
En la web: z = media + L·ruido  →  imagen = z·W + mu.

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
    from keras.datasets import mnist
    (x, y), _ = mnist.load_data()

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
