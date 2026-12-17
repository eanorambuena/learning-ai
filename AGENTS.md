# Instrucciones para agentes

## Identidad de git

- Los commits se hacen **siempre con la identidad del usuario**, nunca con la del modelo o agente (`Claude <noreply@anthropic.com>` u otra).
- Identidad: `Emmanuel Norambuena <eanorambuena@uc.cl>` (la misma de los commits existentes), como **autor y committer**.
- Antes del primer commit en un entorno nuevo, configurarla en el repo:

  ```bash
  git config user.name "Emmanuel Norambuena"
  git config user.email "eanorambuena@uc.cl"
  ```

- Verificar con `git log --format='%an <%ae> | %cn <%ce>' -1` después de commitear.

## Nombres de las familias de modelos

Cada familia nueva toma el **siguiente nombre de esta lista**, en orden (no se inventan ni se saltan nombres). Se escriben como en su idioma original (Schiphol, no "Schipol").

| # | Familia | Estado |
|---|---|---|
| 1 | Santiago | entrenado: mini transformers (22–23_v3, v1–v5) |
| 2 | Andes | entrenado (v1–v4; antes "Santiago") |
| 3 | Ezeiza | entrenado |
| 4 | Florianópolis | entrenado (v1–v5, v5-ES) |
| 5 | Biscay | v1 entrenado (antes "Schipol"); v2 con *annealing* |
| 6 | Schiphol | v1 detenida: loss estancada en ~6,0 (LR 7,48e-4 + 1000 steps de warmup, muy agresivo para ancho 768; ver nb34). Relanzar con warmup 2000 y LR ~5e-4. **v2 = Biscay v3 idéntico + MoE** (nb37: 8 expertos top-1, ~176M params totales, ~38M activos) |
| 7 | Eindhoven | futuro |
| 8 | Maastricht | futuro |

**Prohibido escalar más el cómputo** (desde Schiphol v1: ~63M params, ~1.3B tokens, ~7 h en la GPU local). Ningún modelo nuevo usa más parámetros, tokens o cómputo de entrenamiento que Schiphol v1. Las mejoras vienen de la arquitectura y de técnicas nuevas, no del tamaño: Schiphol v2 = Biscay v3 exacto (mismo tamaño, datos y receta) + MoE, para medir solo el efecto del MoE (MoE puede sumar parámetros totales solo con el mismo cómputo activo por token). **Excepción: la familia Vero** (traductores), que replica el entrenamiento del paper aunque use algo más de cómputo que Schiphol.

**Traductores: familia Vero** (aparte de la lista, que es para modelos de lenguaje). Vero v0 (notebook 36) es la réplica literal del Transformer Base de *Attention Is All You Need*, en→es, sin mejoras propias; Vero v1 tendrá las mejoras que se identifiquen al estudiar v0. El nombre viene de la leyenda del *"xe vero"*: en italiano *vero* es "verdadero" y en veneciano es "vidrio", y ese malentendido salvó la Pala d'Oro de Napoleón. Las siguientes son Vero v2, v3, etc.

## Correr notebooks con papermill

Los entrenamientos largos se corren con [papermill](https://papermill.readthedocs.io) (v2.7) con el entorno `tfenv` activo (GPU RTX 3060 en WSL2), no desde Jupyter.

- **Desde `notebooks/nlp/`**: los checkpoints se guardan relativos al directorio actual (`checkpoints/<modelo>/`) y `nlp_lib` se busca ahí.
- **Un archivo por corrida** (desde Schiphol v2): la salida va a `runs/<notebook>/run_NNN.ipynb` y el original no se toca. Papermill reescribe la salida cada ~30 s sin escritura atómica, así que si se mata el proceso en ese momento el archivo queda truncado. Para tener todo en el original: `join_runs.py <notebook>` (skill `entrenar-modelos`) junta las salidas de todas las corridas en orden. Se commitean el original y los `runs/`. Los ejemplos `X.ipynb X.ipynb` de abajo son el formato antiguo.
- Instalar una vez en `tfenv`: `pip install papermill`.

```bash
cd notebooks/nlp
papermill 27_v3_florianopolis9Mparams_400Mchars.ipynb 27_v3_florianopolis9Mparams_400Mchars.ipynb
```

Para que siga corriendo al cerrar la terminal (son horas), en segundo plano con log:

```bash
nohup papermill X.ipynb X.ipynb --log-output > X.log 2>&1 &
tail -f X.log
```

### Parámetros (`-p`)

- `-p NOMBRE valor` sobrescribe variables de la celda con tag `parameters` (la celda de hiperparámetros). Papermill inserta una celda `injected-parameters` justo después.
- Si el notebook no tiene celda con tag `parameters`, papermill inyecta los valores al inicio y las asignaciones de la celda de hiperparámetros los pisan: **etiquetar esa celda con `parameters`** antes de usar `-p`.

### Un entrenamiento en curso no se arriesga nunca

- Mientras entrena un modelo, todo lo demás (benchmarks, tokenizar, scripts) va **en CPU**: `CUDA_VISIBLE_DEVICES=""`.
- Antes de lanzar algo en paralelo, mirar la RAM libre en WSL (`free -g`; WSL tiene ~11 GB y un entrenamiento grande usa ~8). Si puede gatillar el OOM killer, esperar a que termine.
- No matar procesos, reiniciar WSL ni tocar `.wslconfig` sin preguntar antes.

### Reanudar un entrenamiento cortado

**Modelos nuevos (desde Florianópolis v5-ES y Biscay v2): `nlp_lib/resume.py`.** Reanudación exacta, desde cualquier PC:

- Un tramo de Keras = **1000 steps** en todos los modelos. Al final de cada tramo `BackupAndRestore` guarda pesos + AdamW + epoch en `checkpoints/<modelo>/backup`, y en segundo plano se sube troceado (shards < 100 MB) al GitHub Release `resume-<modelo>` (no va al repo: el repo no crece). Si una subida sigue en curso, se salta esa.
- **El release guarda todos los tramos** (`<modelo>_eN.partK.h5` de cada N), y así se quiere: cada uno es un punto de restauración. `meta.json` apunta siempre al último completo, que es el que se usa al retomar. `ReleaseSync._delete_old` intenta borrar los anteriores, pero dentro del entrenamiento `gh` suele devolver vacío al listar el release (`no se pudieron borrar shards viejos`) y no borra nada: no es un error y no afecta la subida. No arreglarlo ni borrar tramos a mano sin preguntar.
- Al lanzar, se usa el checkpoint **más nuevo** entre el backup local y el del release. Basta volver a correr el mismo comando, en este u otro PC (con `gh` autenticado).
- Los datos dependen solo del step: orden fijo (`SCHEDULE`) y desplazamientos aleatorios con semilla fija + step (`tf.random.stateless_uniform`). Retomar da los mismos batches que sin corte.
- Probado en CPU (corte a mitad de tramo, otro PC sin backup, PC con backup viejo): pesos finales idénticos a la corrida sin corte (diferencia 0.0).
- El `gh` de WSL es viejo: no tiene `release delete-asset` ni `--cleanup-tag`; se usa `gh api`.

**`notebooks/nlp/training.lock.json`: estado de cada entrenamiento entre PCs.** Una entrada por modelo: `estado` (`en curso` / `pausado` / `terminado` / `fallido`), `ultimo_tramo`, `ultimo_subido` (al release), `total_tramos`, `release`, `pc`, `fecha` y `nota`.

- `resume.make_callbacks(..., total=TOTAL_CHUNKS)` lo commitea y pushea **solo ese archivo** al lanzar (`en curso`) y al terminar `model.fit` (`terminado`, o `pausado` si se cortó con `STOP_AT_CHUNK`). En cada tramo solo actualiza la copia local, sin commit.
- Al lanzar avisa si el modelo figura `en curso` en **otro** PC, para no entrenar lo mismo en dos lados. No bloquea, porque el lock puede estar viejo.
- **Pausar sin matar el proceso**: `python -m nlp_lib.resume parar <modelo>` (desde `notebooks/nlp`) crea `checkpoints/<modelo>/STOP`. Al cerrar el tramo en curso, `model.fit` termina limpio: espera la subida, marca `pausado` y papermill guarda el notebook completo. Matar el proceso puede dejar el `.ipynb` truncado si papermill justo lo está escribiendo. Solo aplica a los entrenamientos lanzados después de este cambio. Para retomar, se vuelve a correr el mismo comando.
- Si el proceso se mata o se cae, Keras no avisa: marcarlo a mano desde `notebooks/nlp`, que toma el tramo del release:

  ```bash
  python -m nlp_lib.resume pausado biscay_v3 [nota]   # o fallido / terminado / en_curso
  python -m nlp_lib.resume ver                         # lista el estado de todos
  ```

- Para relanzar **desde cero** un modelo `fallido` (p. ej. Schiphol v1), borrar antes `checkpoints/<modelo>/backup` y el release `resume-<modelo>`: si no, retoma la corrida mala.

**Modelos anteriores:**

1. **Corrida cortada** (Ezeiza v4, Florianópolis v1/v2/v3): `BackupAndRestore` guarda un backup al final de cada epoch en `checkpoints/<modelo>/backup` y lo borra cuando el entrenamiento termina bien. Basta volver a correr el mismo comando, sin parámetros: retoma desde la última epoch completa (la epoch que se cortó a la mitad se repite entera).
2. **Desde un checkpoint guardado** (solo Florianópolis v3, que tiene `RESUME_WEIGHTS` e `INITIAL_EPOCH`): pasar el `*_best.weights.h5` (con o sin estado del optimizador) y las epochs ya completas. El LR coseno continúa desde esa epoch.

   ```bash
   papermill 27_v3_florianopolis9Mparams_400Mchars.ipynb 27_v3_florianopolis9Mparams_400Mchars.ipynb \
     -p RESUME_WEIGHTS checkpoints/florianopolis_v3/florianopolis_v3_best.weights.h5 -p INITIAL_EPOCH 3
   ```

Si cambia la arquitectura (dims, capas, vocab), borrar `checkpoints/<modelo>/` antes de correr: los pesos viejos no cargan.

### Releases: respaldo de tramos y pesos finales

- `resume-<modelo>` guarda **todos** los tramos y no se borra nada de un modelo en uso. GitHub admite como máximo **1000 archivos por release** (~40 tramos de 25 shards); pasado eso, la subida falla y el backup local sigue al día. Solo los modelos que ya no se usan (p. ej. Schiphol v1) se podan a mano: `python -m nlp_lib.resume podar <modelo>` deja los últimos 10 tramos.
- **Pesos finales (desde Schiphol v2) van al release `weights-<modelo>`, no al repo** (el `.git` ya pesa ~2.7 GB): `python -m nlp_lib.resume publicar <modelo>` sube los shards sin optimizador (`*_best_noopt.partK.h5`, benchmark y web), el mejor checkpoint con AdamW troceado, `tokenizer.json` y `val_log.json`. `.gitignore` excluye los `*_noopt.part*.h5` nuevos.
- El notebook 29, `web/export_models.py` y el workflow `web.yml` bajan esos pesos solos si faltan (`python -m nlp_lib.resume bajar <modelo>`).

### Después de correr

- Commitear el notebook con sus salidas y un mensaje con el resultado (p. ej. `feat: Florianópolis v3 run finished (val X.XXXX bits/byte)`).
- Pesos: desde Schiphol v2, `python -m nlp_lib.resume publicar <modelo>` (release `weights-<modelo>`); al repo van el notebook, `runs/`, `tokenizer.json` y `val_log.json`. Modelos anteriores: se commiteaba solo la versión sin optimizador. Los `.weights.h5` con optimizador y `backup/` nunca van al repo.

## Entorno local: ASUS ROG Zephyrus G14 (RTX 3060 Laptop 6 GB) + WSL2

Trucos y problemas ya resueltos. Si se descubre otro, agregarlo acá.

### GPU: TensorFlow solo ve ~3.5 GB de los 6 GB

- Bajo WSL2, el asignador por defecto de TF (BFC) crea la GPU con **3582 MB** aunque esté vacía (`Created device ... with 3582 MB memory` en el log) y se queda sin memoria al pasar ~3 GiB. Modelos chicos (Florianópolis v1/v2, Andes) caben; **Florianópolis v5 (19.8M params) no**: falla con `ResourceExhaustedError` al empezar la epoch 1.
- **Solución**: usar el asignador asíncrono de CUDA, que sí llega a los 6 GB (probado: BFC 3.0 GiB máx., async 6 GiB):

  ```bash
  TF_GPU_ALLOCATOR=cuda_malloc_async papermill X.ipynb X.ipynb --log-output
  ```

- Si se pasa de la VRAM real, WSL puede derramar a RAM del sistema: entrena, pero más lento (mirar ms/step).
- No sirve correr TF desde PowerShell/Windows nativo: TF no soporta GPU en Windows desde 2.10. WSL es la única vía.
- `nvidia-smi` dentro de WSL a veces muestra `0 MiB` usados aunque haya un entrenamiento corriendo: no fiarse de eso para saber si la GPU está libre.
- Con `bash -lc` sin activar el entorno (`source ~/miniconda/bin/activate tfenv`) TF no encuentra la GPU (`No matching devices found for 'GPU:0'`). papermill con `-k tfenv` sí la encuentra.

### WSL se apaga y mata el entrenamiento al cerrar la sesión

WSL apaga la distro cuando en Windows no queda ningún `wsl.exe` abierto (`instanceIdleTimeout` de `.wslconfig`, 15 s por defecto), **aunque adentro haya procesos con `nohup setsid`**. Al cerrarse la sesión de Claude Code o la terminal, el entrenamiento muere a los pocos minutos sin dejar error en el log (ni `Traceback` ni `=== END`) y WSL borra `/tmp` al volver a arrancar. Pasó dos veces seguidas con Schiphol v2 (tramos 53 y 75); en los eventos de Windows (`Get-WinEvent -LogName System`) se ve `Hyper-V-VmSwitch` eliminando la NIC de la VM.

- **Solución**: `.claude/skills/entrenar-modelos/scripts/keepalive.sh <notebook.ipynb>` abre en Windows un `wsl.exe` oculto, independiente de la sesión, que vive mientras corra el papermill de ese notebook y se cierra solo al terminar. `resume.sh` lo llama siempre; a mano solo si se lanzó sin `resume.sh`. `status.sh` muestra si está activo. Probado: se abre, no se duplica y se cierra solo.
- Defensa de fondo: `[general]` `instanceIdleTimeout=-1` en `%USERPROFILE%\.wslconfig` desactiva el apagado automático de la distro desde el próximo arranque de WSL. **Ya configurado en el ThinkPad P16v (`NTCCLVRADADO044`, 2026-12-17).** En otro PC, preguntar antes de tocar `.wslconfig`. Se usan las dos defensas: el keepalive no depende de la configuración del PC.
- Si igual se cae, no se pierde nada salvo el tramo en curso: relanzar con `resume.sh`, que retoma desde el backup local.

### Que el computador no se suspenda en entrenamientos largos

Windows suspendía el equipo por inactividad y cortaba el entrenamiento. Se desactivó suspender e hibernar por inactividad, enchufado y con batería (la tapa cerrada sí suspende, y la batería crítica hiberna, a propósito):

```powershell
powercfg /change standby-timeout-ac 0; powercfg /change standby-timeout-dc 0
powercfg /change hibernate-timeout-ac 0; powercfg /change hibernate-timeout-dc 0
```

Con batería y la GPU entrenando se descarga ~2.5 %/min (Turbo + GPU a ~40 W). Al nivel crítico Windows **hiberna** (guarda la RAM a disco, también WSL), así que al enchufar y despertar el entrenamiento puede seguir desde donde quedó. El nivel crítico venía en 2 %, muy justo para alcanzar a escribir la hibernación con esa descarga: se subió a 7 % (no requiere administrador):

```powershell
powercfg /setdcvalueindex SCHEME_CURRENT SUB_BATTERY BATLEVELCRIT 7; powercfg /setactive SCHEME_CURRENT
```

Bajar el brillo sin administrador: `(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods).WmiSetBrightness(1,0)`.

### GPU pegada a 40 W con la pantalla apagada / bloqueada

Con la pantalla apagada por inactividad (y la sesión bloqueada), la GPU queda limitada a **40 W de 80 W** aunque esté enchufada con el cargador de barril y en Turbo: `nvidia-smi --query-gpu=enforced.power.limit,power.draw,clocks.sm --format=csv` muestra `40.00 W` y el reloj en ~450 MHz (de 2100), con *SW Power Cap* activo. El entrenamiento va a menos de la mitad de velocidad (Biscay v1: 0.43 s/step en vez de 0.19).

- Al desbloquear y prender la pantalla sube al instante a ~69 W y ~1760 MHz.
- **Solución**: que la pantalla nunca se apague por inactividad (no requiere administrador):

  ```powershell
  powercfg /change monitor-timeout-ac 0; powercfg /change monitor-timeout-dc 0
  ```

- No sirven: cambiar de plan de energía y volver a Turbo, ni `nvidia-smi -pl 80` (*not supported in current scope*).

### Temperatura y ventiladores

- Con calor la GPU se frena por temperatura (`nvidia-smi -q -d PERFORMANCE`: *HW Thermal Slowdown*, código `0x20`; ~86–89 °C, reloj cae a ~300–900 MHz). Ayuda: base con ventilador, tapa abierta, parte trasera elevada, ventanas abiertas; entrenar de noche.
- Ventiladores al máximo / modo Turbo: **por ahora solo a mano** (Armoury Crate, o Fn+F5 para cambiar Silencioso/Rendimiento/Turbo). Desde WSL no hay acceso a los ventiladores, y la interfaz WMI de ASUS (`root/wmi` → `AsusAtkWmi_WMNB`) da *Acceso denegado* sin administrador. G-Helper no está instalado. Pendiente: automatizarlo.
