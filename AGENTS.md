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

## Correr notebooks con papermill

Los entrenamientos largos se corren con [papermill](https://papermill.readthedocs.io) (v2.7) en el entorno conda `tfenv` (GPU RTX 3060 en WSL2), no desde Jupyter.

- **Desde `notebooks/nlp/`**: los checkpoints se guardan relativos al directorio actual (`checkpoints/<modelo>/`) y `nlp_lib` se busca ahí.
- **En el mismo archivo** (entrada = salida): las salidas quedan guardadas en el notebook y se commitean junto con los resultados.
- Instalar una vez: `conda run -n tfenv pip install papermill`.

```bash
cd notebooks/nlp
conda run -n tfenv papermill 27_v3_florianopolis9Mparams_400Mchars.ipynb 27_v3_florianopolis9Mparams_400Mchars.ipynb
```

Para que siga corriendo al cerrar la terminal (son horas), en segundo plano con log:

```bash
nohup conda run --no-capture-output -n tfenv papermill X.ipynb X.ipynb --log-output > X.log 2>&1 &
tail -f X.log
```

### Parámetros (`-p`)

- `-p NOMBRE valor` sobrescribe variables de la celda con tag `parameters` (la celda de hiperparámetros). Papermill inserta una celda `injected-parameters` justo después.
- Si el notebook no tiene celda con tag `parameters`, papermill inyecta los valores al inicio y las asignaciones de la celda de hiperparámetros los pisan: **etiquetar esa celda con `parameters`** antes de usar `-p`.

### Reanudar un entrenamiento cortado

1. **Corrida cortada** (Ezeiza v4, Florianópolis v1/v2/v3): `BackupAndRestore` guarda un backup al final de cada epoch en `checkpoints/<modelo>/backup` y lo borra cuando el entrenamiento termina bien. Basta volver a correr el mismo comando, sin parámetros: retoma desde la última epoch completa (la epoch que se cortó a la mitad se repite entera).
2. **Desde un checkpoint guardado** (solo Florianópolis v3, que tiene `RESUME_WEIGHTS` e `INITIAL_EPOCH`): pasar el `*_best.weights.h5` (con o sin estado del optimizador) y las epochs ya completas. El LR coseno continúa desde esa epoch.

   ```bash
   conda run -n tfenv papermill 27_v3_florianopolis9Mparams_400Mchars.ipynb 27_v3_florianopolis9Mparams_400Mchars.ipynb \
     -p RESUME_WEIGHTS checkpoints/florianopolis_v3/florianopolis_v3_best.weights.h5 -p INITIAL_EPOCH 3
   ```

Si cambia la arquitectura (dims, capas, vocab), borrar `checkpoints/<modelo>/` antes de correr: los pesos viejos no cargan.

### Después de correr

- Commitear el notebook con sus salidas y un mensaje con el resultado (p. ej. `feat: Florianópolis v3 run finished (val X.XXXX bits/byte)`).
- Pesos: commitear solo la versión sin optimizador (`*_noopt.weights.h5`); los `.weights.h5` con optimizador y `backup/` no se suben.
