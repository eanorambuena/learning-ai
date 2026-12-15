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


def make_callbacks(keras, name, backup_dir, sync=True):
    """BackupAndRestore (cada tramo) + subida al release. Devuelve (callbacks, release_sync, epoch_inicial)."""
    rs = ReleaseSync(name, backup_dir, enabled=sync)
    if sync:
        rs.download_into_backup()
    meta = os.path.join(backup_dir, 'training_metadata.json')
    start = json.load(open(meta))['epoch'] if os.path.exists(meta) else 0

    class _Upload(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            rs.after_backup(epoch + 1)

    cbs = [keras.callbacks.BackupAndRestore(backup_dir, save_freq='epoch', delete_checkpoint=False,
                                            double_checkpoint=True),
           _Upload()]   # después de BackupAndRestore: sube lo recién guardado
    return cbs, rs, start
