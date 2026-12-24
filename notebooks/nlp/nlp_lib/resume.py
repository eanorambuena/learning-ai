"""Reanudación exacta para los modelos nuevos (desde Florianópolis v5-ES / Biscay v2).

Idea:
- Un "tramo" de Keras = CHUNK_STEPS steps (1000 para todos los modelos). BackupAndRestore guarda
  pesos + AdamW + epoch al final de cada tramo en checkpoints/<modelo>/backup (local).
- Ese backup se sube troceado a un GitHub Release `resume-<modelo>` en segundo plano (no va al repo).
  El release guarda TODOS los tramos (puntos de restauración y respaldo): nunca se borran solos.
  Solo los modelos que ya no se usan (p. ej. Schiphol v1, fallido) se podan a mano con
  `python -m nlp_lib.resume podar <modelo>`, que deja los últimos KEEP_CHUNKS tramos. GitHub admite
  como máximo 1000 archivos por release (~40 tramos de 25 shards): pasado eso, la subida falla y el
  backup local sigue al día. Desde otro PC se baja el último (meta.json) y se retoma igual.
  Excepción: un entrenamiento con muchos tramos (Vero: 1000) pasa `keep=N` a make_callbacks y el release
  se poda solo tras cada subida, dejando los últimos N tramos; si no, se llenaría hacia el tramo ~100.
- Los datos dependen solo del step (orden fijo + aleatorio stateless por step), así que retomar
  da exactamente los mismos batches que sin corte.
"""
import json, os, shutil, subprocess, tempfile, threading

import h5py
import numpy as np

CHUNK_STEPS = 1000
SHARD_BYTES = 90 * 2**20  # < 100 MB (sirve también para git)
KEEP_CHUNKS = 10          # tramos que deja `podar` (a mano, solo en modelos que ya no se usan)


def save_sharded(src_h5, out_dir, prefix, keep_optimizer=True, shard_bytes=SHARD_BYTES):
    """Parte un .weights.h5 de Keras en <prefix>.partK.h5 (conserva rutas y atributos)."""
    items, attrs = [], {}
    with h5py.File(src_h5, 'r') as f:
        def visit(name, obj):
            if not keep_optimizer and name.split('/')[0] == 'optimizer':
                return
            if isinstance(obj, h5py.Dataset):
                items.append((name, obj[()]))
            elif obj.attrs:
                attrs[name] = dict(obj.attrs)
        f.visititems(visit)
        root_attrs = dict(f.attrs)
    shards, cur, size = [], [], 0
    for name, arr in items:
        if cur and size + arr.nbytes > shard_bytes:
            shards.append(cur); cur, size = [], 0
        cur.append((name, arr)); size += arr.nbytes
    shards.append(cur)
    os.makedirs(out_dir, exist_ok=True)
    for old in os.listdir(out_dir):
        if old.startswith(prefix + '.part'):
            os.remove(os.path.join(out_dir, old))
    paths = []
    for k, shard in enumerate(shards):
        tmp = os.path.join(tempfile.gettempdir(), f'{prefix}.part{k}.h5')
        with h5py.File(tmp, 'w') as g:
            g.attrs.update(root_attrs)
            for gname, a in attrs.items():
                g.require_group(gname).attrs.update(a)
            for name, arr in shard:
                g.create_dataset(name, data=arr)
        dst = os.path.join(out_dir, f'{prefix}.part{k}.h5')
        shutil.move(tmp, dst); paths.append(dst)
    return paths


def merge_shards(in_dir, prefix, out_path):
    parts = sorted((p for p in os.listdir(in_dir) if p.startswith(prefix + '.part') and p.endswith('.h5')),
                   key=lambda p: int(p.split('.part')[1].split('.')[0]))
    assert parts, f'no hay shards {prefix}.part*.h5 en {in_dir}'
    tmp = out_path + '.tmp'
    with h5py.File(tmp, 'w') as g:
        for p in parts:
            with h5py.File(os.path.join(in_dir, p), 'r') as f:
                g.attrs.update(dict(f.attrs))
                def visit(name, obj):
                    if isinstance(obj, h5py.Dataset):
                        g.create_dataset(name, data=obj[()])
                    elif obj.attrs:
                        g.require_group(name).attrs.update(dict(obj.attrs))
                f.visititems(visit)
    os.replace(tmp, out_path)
    return out_path


def _gh(*args, check=True):
    return subprocess.run(['gh', *args], capture_output=True, text=True, check=check)


def _remote_slug():
    """owner/repo de `origin` (gh api no siempre deduce {owner}/{repo} dentro del entrenamiento)."""
    url = subprocess.run(['git', 'remote', 'get-url', 'origin'], capture_output=True, text=True).stdout.strip()
    return url.split('github.com')[-1].lstrip(':/').removesuffix('.git')


def release_assets(tag):
    """[{name, apiUrl}] de todos los archivos del release `tag`."""
    err = ''
    for _ in range(2):
        r = _gh('release', 'view', tag, '--json', 'assets', check=False)
        try:
            assets = json.loads(r.stdout)['assets']
            if assets:
                return assets
        except (ValueError, KeyError):
            err = (r.stderr or '').strip()[:300]
    r = _gh('api', '--paginate', f'repos/{_remote_slug()}/releases/tags/{tag}',
            '--jq', '.assets[] | {name: .name, apiUrl: .url}', check=False)
    if r.returncode == 0:
        return [json.loads(line) for line in r.stdout.splitlines() if line.strip()]
    raise RuntimeError(f'no se pudo listar {tag}: rc={r.returncode} stderr={(r.stderr or err).strip()[:300]!r}')


def _asset_chunk(name):
    """Tramo de un shard `<modelo>_e<N>.part<K>.h5`, o None si el archivo no es un shard."""
    if name == 'meta.json' or '_e' not in name:
        return None
    try:
        return int(name.rsplit('_e', 1)[1].split('.')[0])
    except ValueError:
        return None


def prune_release(tag, keep=KEEP_CHUNKS, upto=None, dry_run=False):
    """Deja en el release `tag` solo los shards de los últimos `keep` tramos (hasta `upto`, si se da) y borra
    los anteriores. meta.json y los archivos que no son shards no se tocan. Devuelve (borrados, conservados)."""
    assets = release_assets(tag)
    chunks = sorted({c for a in assets if (c := _asset_chunk(a['name'])) is not None and (upto is None or c <= upto)})
    kept = chunks[-keep:] if keep > 0 else []
    old = set(chunks) - set(kept)
    doomed = [a for a in assets if _asset_chunk(a['name']) in old]
    if not dry_run:
        for a in doomed:
            _gh('api', '-X', 'DELETE', a['apiUrl'], check=False)   # apiUrl = .../releases/assets/<id numérico>
    return sorted(old), kept


def weights_tag(name):
    """Release con los pesos finales de un modelo (no van al repo: el .git ya pesa ~2.7 GB)."""
    return f'weights-{name}'


def publish_weights(name, ckpt_dir):
    """Sube los pesos finales de `name` al release `weights-<name>`: los shards sin optimizador
    (`<name>_best_noopt.partK.h5`, los que usan el notebook 29 y la web), el mejor checkpoint con AdamW
    troceado (`<name>_best.partK.h5`, para seguir entrenando), tokenizer.json y val_log.json."""
    tag = weights_tag(name)
    noopt = sorted(f for f in os.listdir(ckpt_dir) if f.startswith(f'{name}_best_noopt.part') and f.endswith('.h5'))
    assert noopt, f'no hay {name}_best_noopt.part*.h5 en {ckpt_dir}'
    files = [os.path.join(ckpt_dir, f) for f in noopt]
    files += [os.path.join(ckpt_dir, f) for f in ('tokenizer.json', 'val_log.json') if os.path.exists(os.path.join(ckpt_dir, f))]
    stage = tempfile.mkdtemp(prefix=f'{name}_pub_')
    try:
        best = os.path.join(ckpt_dir, f'{name}_best.weights.h5')
        if os.path.exists(best):
            files += save_sharded(best, stage, f'{name}_best', keep_optimizer=True)
        if _gh('release', 'view', tag, check=False).returncode != 0:
            _gh('release', 'create', tag, '--title', f'Pesos {name}',
                '--notes', f'Pesos finales de {name}. `{name}_best_noopt.partK.h5`: sin optimizador (benchmark y web). '
                           f'`{name}_best.partK.h5`: mejor checkpoint con AdamW. Unir con nlp_lib.resume.merge_shards.')
        for i in range(0, len(files), 10):
            _gh('release', 'upload', tag, *files[i:i + 10], '--clobber')
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    names = {a['name'] for a in release_assets(tag)}
    missing = [os.path.basename(f) for f in files if os.path.basename(f) not in names]
    assert not missing, f'faltan en {tag}: {missing}'
    return sorted(names)


def fetch_weights(name, ckpt_dir):
    """Baja de `weights-<name>` los shards sin optimizador si no están en `ckpt_dir`. True si quedan disponibles."""
    have = [f for f in os.listdir(ckpt_dir) if f.startswith(f'{name}_best_noopt.part')] if os.path.isdir(ckpt_dir) else []
    if have:
        return True
    os.makedirs(ckpt_dir, exist_ok=True)
    r = _gh('release', 'download', weights_tag(name), '-p', f'{name}_best_noopt.part*.h5', '-D', ckpt_dir,
            '--skip-existing', check=False)
    return r.returncode == 0


def upload_extra(name, path, prefix):
    """Sube un .weights.h5 sin optimizador, troceado, al release resume-<name> como <prefix>.partK.h5. El prefijo no
    debe tener '_e' (así `podar` no lo toma por un tramo y no lo borra). True si se subió."""
    assert '_e' not in prefix, prefix
    stage = tempfile.mkdtemp(prefix=f'{name}_extra_')
    try:
        parts = save_sharded(path, stage, prefix, keep_optimizer=False)
        if _gh('release', 'view', f'resume-{name}', check=False).returncode != 0:
            ReleaseSync(name, '')._ensure_release()
        r = _gh('release', 'upload', f'resume-{name}', *parts, '--clobber', check=False)
        print(f'[release] {prefix} ' + ('subido' if r.returncode == 0 else f'NO subido: {r.stderr.strip()[:200]}'), flush=True)
        return r.returncode == 0
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def fetch_extra(name, prefix, out_path):
    """Baja <prefix>.partK.h5 del release resume-<name> y los une en out_path. True si quedó disponible."""
    stage = tempfile.mkdtemp(prefix=f'{name}_extra_')
    try:
        if _gh('release', 'download', f'resume-{name}', '-p', f'{prefix}.part*.h5', '-D', stage, check=False).returncode != 0:
            return False
        if not any(f.startswith(prefix + '.part') for f in os.listdir(stage)):
            return False
        merge_shards(stage, prefix, out_path)
        return True
    finally:
        shutil.rmtree(stage, ignore_errors=True)


# Estado de los generadores aleatorios de Keras (Dropout y otros SeedGenerator). BackupAndRestore no los guarda:
# sin esto, al retomar las máscaras de dropout difieren de las de una corrida sin corte (entrena bien, pero no es
# idéntico). Se guardan junto al backup de cada tramo (y en meta.json del release) y se restauran al retomar.
SEEDS_FILE = 'seeds.json'


def _seed_vars(model):
    return [v for v in model.variables if 'seed_generator_state' in v.path]


def _read_seeds(backup_dir):
    try:
        return json.load(open(os.path.join(backup_dir, SEEDS_FILE)))
    except (OSError, ValueError):
        return None


def save_seeds(model, backup_dir, epoch):
    seeds = [[v.path, [int(x) for x in v.numpy().ravel()]] for v in _seed_vars(model)]
    tmp = os.path.join(backup_dir, SEEDS_FILE + '.tmp')
    json.dump(dict(epoch=epoch, seeds=seeds), open(tmp, 'w'))
    os.replace(tmp, os.path.join(backup_dir, SEEDS_FILE))


def restore_seeds(model, backup_dir, epoch):
    """Restaura los SeedGenerator guardados al final del tramo `epoch`. Devuelve cuántos restauró (0 si no hay o no calzan)."""
    saved, vs = _read_seeds(backup_dir), _seed_vars(model)
    if not saved or saved.get('epoch') != epoch or len(saved['seeds']) != len(vs):
        if vs:
            print(f'[seeds] sin estado de dropout para el tramo {epoch}: las máscaras no serán idénticas a una corrida sin corte', flush=True)
        return 0
    for v, (_, vals) in zip(vs, saved['seeds']):
        v.assign(np.asarray(vals, dtype=v.dtype).reshape(v.shape))
    return len(vs)


class ReleaseSync:
    """Sube el backup local (pesos + AdamW + epoch) troceado a un GitHub Release, en segundo plano.

    Si una subida sigue en curso cuando llega el siguiente tramo, se salta esa (el backup local
    sí se escribe siempre). Se suben primero los shards nuevos y al final el meta.json que los
    declara. No se borra ningún tramo: el release es el respaldo de todo el entrenamiento.
    """

    def __init__(self, name, backup_dir, enabled=True, keep=None):
        self.tag = f'resume-{name}'
        self.name, self.backup_dir, self.enabled, self.keep = name, backup_dir, enabled, keep
        self._thread = None
        self.last_uploaded_epoch = None

    def _ensure_release(self):
        if _gh('release', 'view', self.tag, check=False).returncode != 0:
            _gh('release', 'create', self.tag, '--title', f'Resume {self.name}', '--prerelease',
                '--notes', f'Último checkpoint de {self.name} con AdamW (se reemplaza cada tramo). '
                           f'Lo usa nlp_lib/resume.py; no es un release del proyecto.')

    def _upload(self, epoch):
        try:
            stage = tempfile.mkdtemp(prefix=f'{self.name}_up_')
            # copia consistente del backup antes de trocear (Keras puede reescribirlo en el próximo tramo)
            w = os.path.join(stage, 'latest.weights.h5')
            shutil.copy(os.path.join(self.backup_dir, 'latest.weights.h5'), w)
            seeds = _read_seeds(self.backup_dir)
            parts = save_sharded(w, stage, f'{self.name}_e{epoch}')
            os.remove(w)
            meta = dict(epoch=epoch, parts=[os.path.basename(p) for p in parts])
            if seeds and seeds.get('epoch') == epoch:
                meta['seeds'] = seeds['seeds']
            mp = os.path.join(stage, 'meta.json')
            json.dump(meta, open(mp, 'w'))
            self._ensure_release()
            _gh('release', 'upload', self.tag, *parts, '--clobber')
            _gh('release', 'upload', self.tag, mp, '--clobber')   # meta al final: declara el checkpoint completo
            self.last_uploaded_epoch = epoch
            print(f'\n[release] tramo {epoch} subido a {self.tag} ({len(parts)} shards)', flush=True)
        except Exception as e:
            print(f'\n[release] fallo la subida del tramo {epoch}: {e}', flush=True)
            return
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        if self.keep:   # solo tras una subida completa: el tramo recién subido siempre queda
            try:
                old, kept = prune_release(self.tag, keep=self.keep, upto=epoch)
                if old:
                    print(f'\n[release] podados {len(old)} tramos viejos de {self.tag}; quedan {kept[0]}..{kept[-1]}', flush=True)
            except Exception as e:
                print(f'\n[release] no se pudo podar {self.tag} (no afecta la subida): {e}', flush=True)

    def _assets(self):
        """[{name, apiUrl}] del release. `gh release view --json` falla con releases grandes (devolvía vacío con
        rc=0: Biscay v2, Schiphol v2), así que se reintenta y se cae a `gh api --paginate` (100 por página)."""
        return release_assets(self.tag)

    def after_backup(self, epoch):
        if not self.enabled:
            return
        if self._thread is not None and self._thread.is_alive():
            print(f'\n[release] subida anterior en curso: se salta el tramo {epoch}', flush=True)
            return
        self._thread = threading.Thread(target=self._upload, args=(epoch,), daemon=True)
        self._thread.start()

    def wait(self):
        if self._thread is not None:
            self._thread.join()

    def download_into_backup(self):
        """Usa el checkpoint más nuevo entre el backup local y el del release (estado común entre PCs):
        si el del release es más nuevo (u no hay local), lo baja donde BackupAndRestore lo busca."""
        if _gh('release', 'view', self.tag, check=False).returncode != 0:
            return None
        stage = tempfile.mkdtemp(prefix=f'{self.name}_down_')
        try:
            if _gh('release', 'download', self.tag, '-p', 'meta.json', '-D', stage, check=False).returncode != 0:
                return None
            meta = json.load(open(os.path.join(stage, 'meta.json')))
            local_meta = os.path.join(self.backup_dir, 'training_metadata.json')
            if os.path.exists(os.path.join(self.backup_dir, 'latest.weights.h5')) and os.path.exists(local_meta):
                local_epoch = json.load(open(local_meta))['epoch']
                if local_epoch >= meta['epoch']:
                    print(f'[release] backup local (tramo {local_epoch}) al día con {self.tag} (tramo {meta["epoch"]})')
                    return None
                print(f'[release] {self.tag} (tramo {meta["epoch"]}) es más nuevo que el local (tramo {local_epoch})')
                for f in os.listdir(self.backup_dir):   # quita el local viejo (y su .bkp) antes de reemplazarlo
                    os.remove(os.path.join(self.backup_dir, f))
            for p in meta['parts']:
                _gh('release', 'download', self.tag, '-p', p, '-D', stage)
            os.makedirs(self.backup_dir, exist_ok=True)
            prefix = meta['parts'][0].split('.part')[0]
            merge_shards(stage, prefix, os.path.join(self.backup_dir, 'latest.weights.h5'))
            json.dump(dict(epoch=meta['epoch'], batch=0),
                      open(os.path.join(self.backup_dir, 'training_metadata.json'), 'w'))
            if 'seeds' in meta:
                json.dump(dict(epoch=meta['epoch'], seeds=meta['seeds']), open(os.path.join(self.backup_dir, SEEDS_FILE), 'w'))
            print(f'[release] backup bajado de {self.tag}: tramo {meta["epoch"]}')
            return meta['epoch']
        finally:
            shutil.rmtree(stage, ignore_errors=True)


# --- training.lock.json: estado de cada entrenamiento, en el repo, para coordinar PCs ----------------
# Se escribe y se commitea (solo ese archivo) en momentos clave: al lanzar (en curso) y al terminar
# model.fit (terminado, o pausado si se cortó antes con STOP_AT_CHUNK). Si el proceso se mata o se cae,
# Keras no avisa: se marca a mano con `python -m nlp_lib.resume pausar|fallido|terminado <modelo>`.
# En cada tramo solo se actualiza la copia local (sin commit): serían ~100 commits por corrida.
LOCK_FILE = 'training.lock.json'   # relativo a notebooks/nlp (desde donde se corre papermill)


def _git(*args):
    """git con la identidad del usuario y, si hay gh autenticado, gh como credencial (como push.sh:
    en algunos PCs el SSH falla, así que se usa HTTPS)."""
    cfg = ['-c', 'safe.directory=*', '-c', 'user.name=Emmanuel Norambuena', '-c', 'user.email=eanorambuena@uc.cl']
    try:
        if shutil.which('gh') and _gh('auth', 'status', check=False).returncode == 0:
            cfg += ['-c', 'credential.helper=', '-c', 'credential.helper=!gh auth git-credential']
        return subprocess.run(['git', *cfg, *args], capture_output=True, text=True)
    except OSError as e:   # sin git (p. ej. otro entorno): el lock es opcional, nunca rompe el entrenamiento
        return subprocess.CompletedProcess(args, 1, '', str(e))


def _remote_https():
    url = _git('remote', 'get-url', 'origin').stdout.strip()
    return url.replace('git@github.com:', 'https://github.com/') if url.startswith('git@') else url


def _sync_from_remote():
    """Trae main del remoto si avanza en fast-forward (para leer el lock de otros PCs). Si no se puede
    (árbol sucio que choca, sin red), se sigue con el lock local."""
    _git('pull', '--ff-only', '-q', _remote_https(), 'main')


def read_lock(path=LOCK_FILE):
    try:
        return json.load(open(path, encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def update_lock(name, estado, push=True, path=LOCK_FILE, **fields):
    """Actualiza la entrada de `name` en training.lock.json y la commitea + pushea (best effort:
    si falla, queda modificado localmente y sale con el próximo push manual)."""
    import datetime, socket
    if push:
        _sync_from_remote()
    lock = read_lock(path)
    entry = lock.get(name, {})
    entry.update(fields, estado=estado, release=f'resume-{name}', pc=socket.gethostname(),
                 fecha=datetime.datetime.now().astimezone().isoformat(timespec='seconds'))
    lock[name] = entry
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(dict(sorted(lock.items())), f, ensure_ascii=False, indent=2); f.write('\n')
    if not push:
        return entry
    tramo = entry.get('ultimo_tramo')
    msg = (f'chore(lock): {name} {estado}' + (f' (tramo {tramo}/{entry.get("total_tramos", "?")})' if tramo is not None else '')
           + '\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>'
           '\nClaude-Session: https://claude.ai/code/session_01CpAuys3P3j3LMX59u973f9')
    _git('add', path)
    r = _git('commit', '-q', '-m', msg, '--', path)   # solo el lock: el resto del árbol (notebook en curso) no se toca
    if r.returncode == 0:
        p = _git('push', '-q', _remote_https(), 'HEAD:main')
        print(f'[lock] {name}: {estado}' + ('' if p.returncode == 0 else f' (sin push: {p.stderr.strip()[:200]})'), flush=True)
    return entry


def check_lock(name, path=LOCK_FILE):
    """Avisa si el lock dice que este modelo está entrenando en OTRO PC (no bloquea: puede estar viejo)."""
    import socket
    _sync_from_remote()
    e = read_lock(path).get(name)
    if e and e.get('estado') == 'en curso' and e.get('pc') != socket.gethostname():
        print('\n' + '!' * 70 + f'\n[lock] {name} figura EN CURSO en {e.get("pc")} desde {e.get("fecha")} (tramo {e.get("ultimo_tramo")}).'
              '\nSi de verdad sigue corriendo allá, detén este: entrenarían dos PCs lo mismo.\n' + '!' * 70 + '\n', flush=True)
    return e


def stop_file(name):
    """Archivo que pide pausar `name` al final del tramo en curso (relativo a notebooks/nlp)."""
    return os.path.join('checkpoints', name, 'STOP')


def make_callbacks(keras, name, backup_dir, sync=True, total=None, keep=None):
    """BackupAndRestore (cada tramo) + subida al release + training.lock.json.
    `total` = tramos de la corrida completa (TOTAL_CHUNKS): distingue 'terminado' de 'pausado'
    cuando se corta antes con STOP_AT_CHUNK. `keep` = tramos que deja el release (None: todos).
    Devuelve (callbacks, release_sync, epoch_inicial)."""
    rs = ReleaseSync(name, backup_dir, enabled=sync, keep=keep)

    def _lock(fn, *a, **k):   # el lock es opcional: un fallo (sin git, sin red, permisos) solo se avisa
        if not sync:
            return
        try:
            fn(*a, **k)
        except Exception as e:
            print(f'\n[lock] no se pudo actualizar training.lock.json: {e}', flush=True)

    _lock(check_lock, name)
    if sync:
        rs.download_into_backup()
    meta = os.path.join(backup_dir, 'training_metadata.json')
    start = json.load(open(meta))['epoch'] if os.path.exists(meta) else 0

    class _Upload(keras.callbacks.Callback):
        _done, _total = start, total
        def on_train_begin(self, logs=None):
            self._total = total or (self.params or {}).get('epochs')
            if start:
                n = restore_seeds(self.model, backup_dir, start)
                if n:
                    print(f'[seeds] restaurados {n} generadores de dropout del tramo {start}', flush=True)
            _lock(update_lock, name, 'en curso', ultimo_tramo=start, total_tramos=self._total)
        def on_epoch_end(self, epoch, logs=None):
            self._done = epoch + 1
            save_seeds(self.model, backup_dir, epoch + 1)   # antes de subir: el upload lo copia al meta.json
            rs.after_backup(epoch + 1)
            # solo local, sin commit: si se corta a la fuerza, `pausado` lo commitea con el tramo real
            _lock(update_lock, name, 'en curso', push=False, ultimo_tramo=epoch + 1,
                  ultimo_subido=rs.last_uploaded_epoch)
            # propio: pausa segura. `python -m nlp_lib.resume parar <modelo>` crea STOP; al cerrar el tramo,
            # model.fit termina limpio (on_train_end espera la subida y marca 'pausado') y papermill guarda el
            # notebook entero. Matar el proceso puede truncar el .ipynb si justo lo está escribiendo.
            if os.path.exists(stop_file(name)):
                os.remove(stop_file(name))
                print(f'\n[parar] STOP encontrado: pausa segura al final del tramo {epoch + 1}', flush=True)
                self.model.stop_training = True
        def on_train_end(self, logs=None):
            if sync:
                rs.wait()   # que la última subida termine antes de declarar el estado
            fin = self._total is not None and self._done >= self._total
            _lock(update_lock, name, 'terminado' if fin else 'pausado', ultimo_tramo=self._done,
                  ultimo_subido=rs.last_uploaded_epoch)

    cbs = [keras.callbacks.BackupAndRestore(backup_dir, save_freq='epoch', delete_checkpoint=False,
                                            double_checkpoint=True),
           _Upload()]   # después de BackupAndRestore: sube lo recién guardado
    return cbs, rs, start


def _release_epoch(name):
    """Tramo del checkpoint completo en el release (su meta.json), o None."""
    stage = tempfile.mkdtemp(prefix=f'{name}_meta_')
    try:
        if _gh('release', 'download', f'resume-{name}', '-p', 'meta.json', '-D', stage, check=False).returncode:
            return None
        return json.load(open(os.path.join(stage, 'meta.json')))['epoch']
    finally:
        shutil.rmtree(stage, ignore_errors=True)


if __name__ == '__main__':
    # Desde notebooks/nlp:  python -m nlp_lib.resume pausado|fallido|terminado|en_curso <modelo> [nota]
    #                       python -m nlp_lib.resume ver
    #                       python -m nlp_lib.resume parar <modelo>   (pausa segura al final del tramo)
    #                       python -m nlp_lib.resume publicar <modelo>   (pesos finales -> release weights-<modelo>)
    #                       python -m nlp_lib.resume bajar <modelo>      (shards sin optimizador desde weights-<modelo>)
    #                       python -m nlp_lib.resume podar <modelo> [--probar]   (deja los últimos KEEP_CHUNKS tramos;
    #                       solo para modelos que ya no se usan, p. ej. schiphol)
    import sys
    args = sys.argv[1:]
    if args and args[0] == 'publicar':   # pesos finales -> release weights-<modelo>
        print(f'{weights_tag(args[1])}:', publish_weights(args[1], os.path.join('checkpoints', args[1])))
        sys.exit(0)
    if args and args[0] == 'bajar':      # shards sin optimizador desde weights-<modelo>
        print('ok' if fetch_weights(args[1], os.path.join('checkpoints', args[1])) else 'no se pudo bajar')
        sys.exit(0)
    if args and args[0] == 'podar':
        dry = '--probar' in args
        names = [a for a in args[1:] if not a.startswith('--')]
        for n in names:
            old, kept = prune_release(f'resume-{n}', dry_run=dry)
            verb = 'se borrarían' if dry else 'borrados'
            print(f'resume-{n}: {verb} {len(old)} tramos ({old[0]}..{old[-1]})' if old else f'resume-{n}: nada que borrar',
                  f'| quedan {kept[0]}..{kept[-1]}' if kept else '')
        sys.exit(0)
    if not args or args[0] == 'ver':
        for k, v in read_lock().items():
            print(f'{k:22s} {v.get("estado", "?"):10s} tramo {v.get("ultimo_tramo")}/{v.get("total_tramos")} '
                  f'(subido {v.get("ultimo_subido")}) en {v.get("pc")} · {v.get("fecha")}'
                  + (f' · {v["nota"]}' if v.get('nota') else ''))
        sys.exit(0)
    if args[0] == 'parar':   # pausa segura: el entrenamiento se detiene solo al cerrar (y subir) el tramo en curso
        open(stop_file(args[1]), 'w').close()
        print(f'{stop_file(args[1])} creado: {args[1]} se pausará al final del tramo en curso (≤1000 steps).')
        sys.exit(0)
    estado, name = args[0].replace('_', ' '), args[1]
    assert estado in ('pausado', 'fallido', 'terminado', 'en curso'), estado
    sub = _release_epoch(name)
    extra = dict(ultimo_subido=sub, ultimo_tramo=sub) if sub is not None else {}
    if len(args) > 2:
        extra['nota'] = ' '.join(args[2:])
    print(update_lock(name, estado, **extra))
