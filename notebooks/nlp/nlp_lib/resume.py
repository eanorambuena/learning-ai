"""Reanudación exacta para los modelos nuevos (desde Florianópolis v5-ES / Biscay v2).

Idea:
- Un "tramo" de Keras = CHUNK_STEPS steps (1000 para todos los modelos). BackupAndRestore guarda
  pesos + AdamW + epoch al final de cada tramo en checkpoints/<modelo>/backup (local).
- Ese backup se sube troceado a un GitHub Release `resume-<modelo>` en segundo plano (reemplaza
  el anterior: no crece el repo). Desde otro PC, o si se perdió el disco, se baja y se retoma igual.
- Los datos dependen solo del step (orden fijo + aleatorio stateless por step), así que retomar
  da exactamente los mismos batches que sin corte.
"""
import json, os, shutil, subprocess, tempfile, threading

import h5py

CHUNK_STEPS = 1000
SHARD_BYTES = 90 * 2**20  # < 100 MB (sirve también para git)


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


class ReleaseSync:
    """Sube el backup local (pesos + AdamW + epoch) troceado a un GitHub Release, en segundo plano.

    Si una subida sigue en curso cuando llega el siguiente tramo, se salta esa (el backup local
    sí se escribe siempre). El release queda siempre con un solo checkpoint completo: se sube
    primero los shards nuevos y al final el meta.json que los declara.
    """

    def __init__(self, name, backup_dir, enabled=True):
        self.tag = f'resume-{name}'
        self.name, self.backup_dir, self.enabled = name, backup_dir, enabled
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
            parts = save_sharded(w, stage, f'{self.name}_e{epoch}')
            os.remove(w)
            meta = dict(epoch=epoch, parts=[os.path.basename(p) for p in parts])
            mp = os.path.join(stage, 'meta.json')
            json.dump(meta, open(mp, 'w'))
            self._ensure_release()
            _gh('release', 'upload', self.tag, *parts, '--clobber')
            _gh('release', 'upload', self.tag, mp, '--clobber')   # meta al final: declara el checkpoint completo
            self.last_uploaded_epoch = epoch
            print(f'\n[release] tramo {epoch} subido a {self.tag} ({len(parts)} shards)', flush=True)
            self._delete_old(epoch)
        except Exception as e:
            print(f'\n[release] fallo la subida del tramo {epoch}: {e}', flush=True)
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    def _assets(self):
        """[{name, url/id}] del release. `gh api repos/{owner}/{repo}/...` a veces devuelve vacío dentro del
        entrenamiento (Biscay v2: tramos 25-36), así que se usa `gh release view --json` y se reintenta."""
        for _ in range(3):
            r = _gh('release', 'view', self.tag, '--json', 'assets', check=False)
            try:
                return json.loads(r.stdout)['assets']
            except (ValueError, KeyError):
                err = (r.stderr or '').strip()[:300]
        raise RuntimeError(f'no se pudo listar {self.tag}: rc={r.returncode} stderr={err!r}')

    def _delete_old(self, epoch):
        """Borra shards de tramos ANTERIORES a `epoch` (nunca los de un tramo igual o más nuevo: otra subida
        podría estar en curso). El gh de WSL no tiene delete-asset: se borra por API con su apiUrl."""
        try:
            for a in self._assets():
                name = a['name']
                if name == 'meta.json' or '_e' not in name:
                    continue
                try:
                    e = int(name.rsplit('_e', 1)[1].split('.')[0])
                except ValueError:
                    continue
                if e < epoch:
                    _gh('api', '-X', 'DELETE', a['apiUrl'], check=False)   # apiUrl = .../releases/assets/<id numérico>
        except Exception as e:
            print(f'\n[release] no se pudieron borrar shards viejos de {self.tag}: {e}', flush=True)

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


def make_callbacks(keras, name, backup_dir, sync=True, total=None):
    """BackupAndRestore (cada tramo) + subida al release + training.lock.json.
    `total` = tramos de la corrida completa (TOTAL_CHUNKS): distingue 'terminado' de 'pausado'
    cuando se corta antes con STOP_AT_CHUNK. Devuelve (callbacks, release_sync, epoch_inicial)."""
    rs = ReleaseSync(name, backup_dir, enabled=sync)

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
            _lock(update_lock, name, 'en curso', ultimo_tramo=start, total_tramos=self._total)
        def on_epoch_end(self, epoch, logs=None):
            self._done = epoch + 1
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
    import sys
    args = sys.argv[1:]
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
