"""Une shards *.partN.h5 (pesos sin optimizador partidos por el límite de 100 MB de GitHub) en un solo .weights.h5.
Uso: python merge_shards.py <carpeta> <prefijo> <salida.weights.h5>
  p. ej. python merge_shards.py notebooks/nlp/checkpoints/schipol schipol_best_noopt /tmp/schipol_best_noopt.weights.h5
Recuerda: en Keras 3 llamar al modelo una vez (model(np.zeros((1, W), np.int32))) ANTES de model.load_weights(salida)."""
import os, sys, h5py
d, prefix, out = sys.argv[1:4]
parts = sorted((p for p in os.listdir(d) if p.startswith(prefix + '.part')), key=lambda p: int(p.split('.part')[1].split('.')[0]))
assert parts, f'no hay {prefix}.partN.h5 en {d}'
with h5py.File(out + '.tmp', 'w') as g:
    for p in parts:
        with h5py.File(os.path.join(d, p), 'r') as f:
            g.attrs.update(dict(f.attrs))
            def visit(name, obj):
                if isinstance(obj, h5py.Dataset): g.create_dataset(name, data=obj[()])
                elif obj.attrs: g.require_group(name).attrs.update(dict(obj.attrs))
            f.visititems(visit)
os.replace(out + '.tmp', out)
print(f'{len(parts)} shards -> {out} ({os.path.getsize(out) / 2**20:.1f} MB)')
