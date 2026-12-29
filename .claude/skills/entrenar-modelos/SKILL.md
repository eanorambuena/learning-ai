---
name: entrenar-modelos
description: Cómo entrenar, reanudar, benchmarkear y publicar los modelos de este repo (Florianópolis, Biscay v1, etc.) en el PC local con GPU en WSL2. Usar al lanzar o retomar un entrenamiento, al subir pesos, al correr el notebook 29 de benchmarks o al actualizar la web con resultados.
---

# Entrenar modelos en este repo

Complementa `AGENTS.md`; manda AGENTS.md si algo choca, salvo donde se aclara abajo. **No editar AGENTS.md** (pedido del usuario).

## 0. Comandos rápidos (desde Git Bash, en la raíz del repo)

| Para | Comando |
|---|---|
| Ver estado: procesos, GPU (uso, temperatura, throttling), RAM y log | `bash .claude/skills/entrenar-modelos/scripts/status.sh 30_biscay.log` |
| ¿Está libre la GPU? (exit 0 = libre) | `bash .claude/skills/entrenar-modelos/scripts/gpu_free.sh` |
| **Lanzar o reanudar** (verifica la GPU, hace pull, dice desde dónde retoma, lanza en segundo plano y arranca el loop que commitea `resume/`) | `bash .claude/skills/entrenar-modelos/scripts/resume.sh 30_biscay38Mparams_wiki_fineweb.ipynb 30_biscay.log biscay` |
| **Pausar de forma segura** (al final del tramo en curso; sin truncar el notebook) | `wsl.exe -e bash -c "source ~/tfenv/bin/activate && cd <repo>/notebooks/nlp && python -m nlp_lib.resume parar <modelo>"` (con `tfenv`: el python del sistema no tiene numpy) |
| Unir shards de pesos (benchmark, inferencia) | `python .claude/skills/entrenar-modelos/scripts/merge_shards.py <carpeta> <prefijo> <salida.weights.h5>` |
| **Mantener WSL vivo** (si se lanzó sin `resume.sh`; idempotente) | `bash .claude/skills/entrenar-modelos/scripts/keepalive.sh <notebook.ipynb>` |
| **Publicar pesos finales** (release `weights-<modelo>`, no el repo) / bajarlos | `python -m nlp_lib.resume publicar <modelo>` / `bajar <modelo>` (desde `notebooks/nlp`, con `tfenv`) |
| Podar un release `resume-` (**solo modelos que ya no se usan**, deja los últimos 10 tramos) | `python -m nlp_lib.resume podar <modelo> [--probar]` |
| Pull / push | `scripts/fetch.sh` + `git rebase -q --autostash origin/main` / `scripts/push.sh` |

El allocator de GPU (`TF_GPU_ALLOCATOR=cuda_malloc_async`) y el entorno `tfenv` ya los pone `run_notebook.sh`. **Ninguna ruta está fija**: `scripts/config.sh` deduce la raíz del repo de la ubicación de los scripts (sirve desde Git Bash con el repo en `C:\...`, desde Windows con el repo en `\\wsl.localhost\...` o desde WSL), la URL de `origin` y el entorno `tfenv` (venv `~/tfenv` o conda `~/miniconda`). Si en un PC algo no se detecta bien, sobrescribirlo en `.claude/skills/entrenar-modelos/.env` (ignorado por git): `WSL_DISTRO`, `WSL_REPO`, `REMOTE_URL`, `TFENV_ACTIVATE`.

## 1. Entorno (lo que de verdad funciona)

- **Python/TF:** el entorno se llama `tfenv` en todos los PCs, pero varía cómo está instalado: venv en `~/tfenv` (PC con RTX PRO 2000) o conda en `~/miniconda/envs/tfenv` (ASUS G14 con RTX 3060). `config.sh` elige el que exista.
- **GPU:** NVIDIA RTX PRO 2000 Blackwell, 8 GB. AGENTS.md dice RTX 3060 6 GB y no se corrige. TF solo la usa en WSL. Siempre `export TF_GPU_ALLOCATOR=cuda_malloc_async`: con el asignador por defecto TF ve ~3.5 GB, con el async ~5.2 GB.
- **Llamar a WSL desde Git Bash:** anteponer `MSYS_NO_PATHCONV=1` si se pasan rutas `/mnt/...`. Si no, Git Bash las reescribe. Filtrar la salida con `| tr -d '\0'`.
- **WSL se apaga y mata el entrenamiento al cerrar la sesión.** WSL apaga la distro cuando en Windows no queda ningún `wsl.exe` abierto (`instanceIdleTimeout` de `.wslconfig`, 15 s por defecto), aunque adentro haya procesos con `nohup setsid`. El entrenamiento muere sin error en el log (sin `Traceback` ni `=== END`) a los pocos minutos de cerrarse la sesión de Claude Code o la terminal; en los eventos de Windows se ve `Hyper-V-VmSwitch` eliminando la NIC de la VM. Pasó dos veces con Schiphol v2. Al reiniciar, WSL **borra `/tmp`** (datasets descargados y logs).
  - **Solución: `scripts/keepalive.sh <notebook>`**, que `resume.sh` llama solo. Abre en Windows un `wsl.exe` oculto, independiente de la sesión, que vive mientras corra el papermill de ese notebook y se cierra solo al terminar. Es idempotente. Si el entrenamiento se lanzó sin `resume.sh`, correrlo a mano. `status.sh` muestra si está activo.
  - Defensa de fondo: `[general]` `instanceIdleTimeout=-1` en `%USERPROFILE%\.wslconfig` desactiva el apagado automático. Aplica al próximo arranque de WSL. Ya configurado en el ThinkPad P16v (`NTCCLVRADADO044`); en otro PC, **preguntar antes de tocar `.wslconfig`**.
  - Si igual se cae: el backup local guarda el último tramo completo; relanzar con `resume.sh`.
- **RAM de WSL: ~15.7 GB.** Python mata el proceso por OOM sin aviso si se pasa (p. ej. listas de Python gigantes: usar numpy).
- **Error `Wsl/Service/E_UNEXPECTED`:** el usuario corre `wsl --shutdown`. El agente no debe hacerlo.

## 2. Lanzar un entrenamiento

Script de lanzamiento: `scripts/run_notebook.sh`. Uso:

```bash
# mejor: scripts/resume.sh (lo lanza igual, despegado). A mano, desde WSL en la raíz del repo:
nohup setsid bash .claude/skills/entrenar-modelos/scripts/run_notebook.sh 30_biscay38Mparams_wiki_fineweb.ipynb 30_biscay.log >/dev/null 2>&1 &
```

- **Cada corrida va a su propio archivo:** `notebooks/nlp/runs/<notebook>/run_NNN.ipynb`. El original no se toca. Motivo: papermill reescribe la salida cada ~30 s sin escritura atómica, y matar el proceso en ese momento trunca el archivo. Así un corte solo daña la corrida en curso.
- **Juntar las corridas en el original:** `python ../../.claude/skills/entrenar-modelos/scripts/join_runs.py <notebook>` desde `notebooks/nlp`. Deja el código del original y, en cada celda, las salidas de cada corrida en orden, bajo el encabezado `── corrida N ──`. Las corridas truncadas se saltan con un aviso. Se commitean el original juntado y los `runs/`.
- Corre papermill en `notebooks/nlp/`. Escribe en `notebooks/nlp/<log>` y agrega al final `=== END <notebook> rc=<código> <hora>`.
- Se le pueden pasar más argumentos, que van directo a papermill: `-p NOMBRE valor`.
- **Antes de una corrida larga, hacer una prueba corta** con salida a `/tmp/x.ipynb`. Bajar `MAX_CHARS`, `FINEWEB_CHARS`, `TOKENIZER_CHARS`, `EPOCHS=1` y `WARMUP_STEPS=10`, y usar otro `CKPT_NAME`. Con pocos steps, `WARMUP_STEPS` grande hace fallar el `CosineDecay` (`decay_steps` negativo).
- **Vigilar:** Monitor con `tail -F` del log y `grep` de progreso **y de errores** (`Traceback|Error|Killed|=== END`). No filtrar líneas de descarga que se repiten.
- **Confirmar con el usuario antes de lanzar algo nuevo**, salvo que lo haya pedido explícitamente.

## 3. Reanudar

**Pausar (modelos con `nlp_lib/resume.py`):** `python -m nlp_lib.resume parar <modelo>` desde `notebooks/nlp`. Crea `checkpoints/<modelo>/STOP`, y al cerrar el tramo `model.fit` termina solo: espera la subida al release, marca `pausado` y papermill guarda el notebook entero.
- **Nunca pausar matando el kernel o papermill.** Si papermill justo escribía el `.ipynb`, queda truncado (`UnicodeDecodeError ... unexpected end of data` al relanzar). Si pasa: comparar las celdas de código con `git show HEAD:<nb>` y restaurar con `git checkout -- <nb>`. Los pesos no se pierden, porque están en el backup.
- Matar el proceso solo si `parar` no aplica (entrenamiento lanzado antes de que existiera). En ese caso esperar a que suba un tramo nuevo: `ultimo_subido` va siempre un tramo detrás de `ultimo_tramo` en el lock, así que hay que esperar a que **cambie**, no a que sean iguales.
- Retomar: el mismo comando de lanzamiento.

| Situación | Qué hacer |
|---|---|
| Corte en el mismo PC (hay `checkpoints/<modelo>/backup/`) | Volver a correr el mismo comando, sin parámetros. `BackupAndRestore` retoma con el estado del optimizador. |
| Otro PC o sin backup, **Biscay v1 en adelante** | `git pull` y el mismo comando, sin parámetros. El notebook ve `checkpoints/<modelo>/resume/progress.json`, une los shards `*_last_noopt.partN.h5`, reusa `tokenizer.json`, pone el LR coseno en el step correcto y sigue desde el tramo siguiente. |
| Florianópolis v3/v5, a mano | `-p RESUME_WEIGHTS checkpoints/<m>/<m>_best.weights.h5 -p INITIAL_EPOCH <n>` |

**Diseño de Biscay v1** (notebook 30):
- Cada epoch se parte en `SUBEPOCHS=4` tramos de ~40 min. Cada tramo valida, guarda el best y escribe el punto de reanudación portable.
- `INITIAL_EPOCH` cuenta **tramos**, no epochs.
- Los pesos de 38M params (~150 MB) pasan el límite de 100 MB de GitHub, así que se guardan **en shards de <90 MB** (`save_sharded_noopt` / `merge_shards` del notebook), en float32 exacto y sin optimizador.
- Al retomar desde git, AdamW reinicia sus momentos, que se recuperan en pocos cientos de steps.
- No cambiar `SUBEPOCHS` ni `BATCH_SIZE` a mitad de un entrenamiento: el notebook falla a propósito si cambian.
- Si cambia la arquitectura, borrar `checkpoints/<modelo>/`, incluidos `resume/` y `tokenizer.json`.

**Commitear los puntos de reanudación durante el entrenamiento:** usar `scripts/commit_resume_loop.sh <ckpt_name> <log>` en segundo plano. Commitea y sube `resume/` + `tokenizer.json` cada vez que cambia `progress.json`, y termina al ver `=== END` en el log.

## 4. Git

- **Autor y committer:** la identidad del usuario, configurada en el repo (ver AGENTS.md). Los scripts no la fijan.
- **Pull antes de commitear:** `scripts/fetch.sh`, seguido de `git rebase -q --autostash origin/main`.
- **Push:** el SSH de Windows falla. Si `gh` está autenticado en WSL, `push.sh`/`fetch.sh` usan HTTPS con `gh`; si no, la URL de `origin` tal cual: `bash .claude/skills/entrenar-modelos/scripts/push.sh`. Imprime cuántos commits quedan sin subir: `0` = ok. Si no es 0, rebase sobre `origin/main` y reintentar.
- **Qué se sube:**
  - el notebook con sus salidas;
  - pesos: **desde Schiphol v2 no van al repo** sino al release `weights-<modelo>` (`python -m nlp_lib.resume publicar <modelo>`, con y sin optimizador). Antes: shards `*_noopt.partN.h5` en el repo;
  - `tokenizer.json`;
  - `resume/`.
- **Qué nunca se sube:** `*.weights.h5` con optimizador, `backup/`, `*.log`, `*.pid` ni scripts temporales.
- **Mensaje al terminar:** `feat: <Modelo> run finished (val X.XXXX bits/byte; <anterior>: Y.YYYY)`.
- **Quitar el optimizador** de un `.weights.h5` viejo: `scripts/strip_opt.py src dst`.

## 5. Después de entrenar: benchmark y web

1. **Agregar el modelo a `MODELS`** en `notebooks/nlp/29_benchmarks.ipynb`. Para los BPE: `bpe_model(id, título, carpeta, stem, chars, embed_dim, ff, full_emb=True, version=, num_layers=)`.
   - Si los pesos están en shards, unirlos antes. Ojo: `bpe_model` asume 8 heads; Biscay v1 usa 10, así que hay que agregar ese parámetro.
2. **Correr el benchmark en GPU** con `run_notebook.sh 29_benchmarks.ipynb 29.log`, que tarda ~10 min.
   - Actualiza `web/site/benchmarks.json`.
   - Métricas: WikiText-103 test en bits/byte, BLiMP y LAMBADA.
3. **Actualizar la web** (`web/site/benchmarks.js`: lista `PENDING`; `index.html`: sección Lecciones).
   - En la web, todo ranking es "mayor es mejor".
   - Correr `node --check` en cada archivo de `web/site/*.js`.
4. **Actualizar el roadmap** del `README.md`: tablas de las fases 2 y 3.
5. **Commit y push.**

## 6. Trucos ya aprendidos

- Los modelos Keras 3 subclasificados deben llamarse una vez (`model(np.zeros((1, W), np.int32))`) **antes** de `load_weights`. Si no, los pesos quedan aleatorios sin error.
- `model.evaluate(..., return_dict=True)` para no depender del orden de las métricas.
- **No juntar textos multilingües en un solo `str` de Python:** un carácter no-latino lo pasa a 4 bytes por char. Guardar listas de documentos y tokenizar con `encode_batch`.
- bf16 (`mixed_bfloat16`) funciona; fp16 daba NaN en Andes v4.
- Si la GPU se calienta (>86 °C), se frena: ver AGENTS.md. `status.sh` muestra la temperatura y `clocks_throttle_reasons`: `0x20`/`0x40` = térmico; `0x4` = ahorro de energía en reposo, que es normal.

## 7. Detalles sutiles (fáciles de pasar por alto)

- **`wsl.exe bash -c "... 'a|b' ..."` rompe los `|` aunque estén entre comillas.** Mandar el script por stdin: `wsl.exe bash -s <<'EOS' ... EOS`. Así lo hacen `gpu_free.sh` y `push.sh`.
- **No fiarse de `memory.used`** de `nvidia-smi` en WSL: puede decir 0 MiB en pleno entrenamiento. Usar la utilización y los procesos (`gpu_free.sh`).
- **Una prueba corta que "termina" en segundos con `rc=127`** = no encontró `papermill`: el venv no se activó.
- **Al reiniciar WSL se borra `/tmp`**: se vuelven a descargar WikiText (~300 MB) y FineWeb-Edu (2 GB). Eso no es un error, solo tarda.
- **`BackupAndRestore` gana sobre `resume/`.** Si quedó un `backup/` viejo de otra configuración, borrarlo antes de retomar desde git.
- **`progress.json` se escribe al final y de forma atómica**: si existe, los shards de ese tramo están completos. No copiar shards sueltos sin su `progress.json`.
- **El step del LR al retomar** es `chunks_done × STEPS_PER_CHUNK`, y depende del tamaño del dataset: no cambiar `MAX_CHARS`, `FINEWEB_CHARS` ni `BATCH_SIZE` a mitad de un entrenamiento. El tokenizador sí se reusa solo.
- **`EarlyStopping` reinicia su paciencia al retomar**, y el "best" se protege con `initial_value_threshold` desde `progress.json`.
- **GitHub avisa sobre archivos >50 MB y rechaza >100 MB.** Los shards son de <90 MB; cada punto de control de Biscay v1 suma ~150 MB al historial del repo, así que se commitea cada ~40 min y no más seguido.
- **Los finales de línea de los `.sh` tienen que ser LF** (`.gitattributes`). Con CRLF, bash en WSL falla con `$'\r': command not found`.
- **Mientras se entrena no correr el benchmark (29) ni otra cosa con TF**: compiten por los ~5 GB de VRAM y alguno cae con `ResourceExhaustedError`.
- **Batería:** con la GPU entrenando, se descarga ~2.5 %/min. Al nivel crítico Windows hiberna, y al despertar el entrenamiento suele seguir (AGENTS.md).
