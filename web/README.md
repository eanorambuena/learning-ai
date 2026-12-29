# Web: los modelos en el navegador (TensorFlow.js)

- `export_models.py`: arma Andes v4, Ezeiza v4 y Florianópolis (v1, y v2/v3/v4 si sus pesos y su `tokenizer.json` existen), carga los pesos `*_noopt` y los convierte con `tensorflowjs_converter` a graph models en float16, que quedan en `site/models/`.
- `tfjs_convert.py`: wrapper del converter que evita los imports de `tensorflow_decision_forests` y `jax`, que no hacen falta.
- `site/benchmarks.json`: resultados del notebook `29_benchmarks` (test oficial de WikiText-103, BLiMP y LAMBADA para todos los modelos), que la página muestra en una tabla.
- `site/`: página estática. `bpe.js` reimplementa el BPE byte-level de `tokenizers` , `modelos.js` carga cada modelo (`cache-modelos.js` lo guarda en el dispositivo), `app.js` genera texto con temperatura y top-k, y `benchmarks.js` y `graficos.js` muestran la comparación.
- `/al-dia.js` (del portafolio, mismo dominio): si hay una versión nueva, recarga la página abierta en un momento de calma. No lo hace mientras haya texto generado o un dibujo hecho (`data-ocupada` en `site/index.html`).
- `.github/workflows/web.yml`: exporta los modelos y publica `site/` en GitHub Pages en cada push que toque los pesos o la web.

Para probarla en local:

```bash
python -m venv --system-site-packages ~/tfjsenv && source ~/tfjsenv/bin/activate
pip install --no-deps tensorflowjs tensorflow_hub tf_keras
python web/export_models.py
cd web/site && python -m http.server 8000   # http://localhost:8000
```

Los modelos se exportan con forma fija `(1, ventana)` más un entero `n` con el largo real del texto: con forma dinámica, TF.js daba otros logits. `models.json` guarda el top-5 de Keras para los ids 1..32, así se puede comprobar que TF.js da lo mismo (se comprobó: es igual en todos los modelos).
