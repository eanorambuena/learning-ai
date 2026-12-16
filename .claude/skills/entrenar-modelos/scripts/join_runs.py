"""Junta en el notebook original las salidas de todas sus corridas (runs/<notebook>/run_NNN.ipynb).

Uso, desde notebooks/nlp:  python ../../.claude/skills/entrenar-modelos/scripts/join_runs.py 37_schiphol_v2_38Mparams_moe.ipynb

El código de las celdas es el del original. Las salidas de cada celda son las de cada corrida en orden, separadas
por un encabezado "── corrida N ──". Las celdas se emparejan por id. Una corrida truncada (cortada mientras papermill
escribía) se salta con un aviso. Se puede correr las veces que se quiera: siempre reconstruye desde las corridas.
"""
import json
import sys
from pathlib import Path

nb_path = Path(sys.argv[1])
runs = sorted((nb_path.parent / 'runs' / nb_path.stem).glob('run_*.ipynb'))
if not runs:
    sys.exit(f'no hay corridas en runs/{nb_path.stem}/')
nb = json.loads(nb_path.read_text(encoding='utf-8'))
outs = {c.get('id'): [] for c in nb['cells']}
ok = 0
for r in runs:
    try:
        rn = json.loads(r.read_text(encoding='utf-8'))
    except (ValueError, UnicodeDecodeError):
        print(f'aviso: {r.name} está truncado (corte durante una escritura), se salta')
        continue
    ok += 1
    for c in rn['cells']:
        if c.get('outputs') and c.get('id') in outs:
            head = dict(output_type='stream', name='stdout', text=[f'── {r.stem.replace("run_", "corrida ")} ──\n'])
            outs[c['id']] += [head] + c['outputs']
    print(f'{r.name}: ok')
for c in nb['cells']:
    if c['cell_type'] == 'code':
        c['outputs'] = outs.get(c.get('id'), [])
        c['execution_count'] = None
nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print(f'{nb_path.name}: salidas de {ok} de {len(runs)} corridas juntas')
