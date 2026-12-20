# Learning path

El objetivo del repo es **aprender IA**, no solo LLM. Hasta ahora el camino fue de las redes desde cero hasta el pre-entrenamiento de modelos de lenguaje chicos. Este documento ordena lo que viene, para cubrir las áreas que quedaron afuera.

**Restricciones:** sin presupuesto para GPUs. Todo tiene que correr en la RTX 3060 Laptop (6 GB, ~3.5 GB usables por TF, WSL2), en CPU o en Colab gratis.

**Convenciones:**

- La numeración de notebooks sigue la global del repo (desde el 30) y las versiones van con `_v2`, `_v3`.
- Cada área tiene su carpeta en `notebooks/`.
- El ML clásico usa numeración propia porque se intercala.
- Herramienta por área: **Keras** para redes (visión, generativos, RL, LLM), **scikit-learn** para ML clásico, `gymnasium` para entornos de RL. PyTorch basta con saber leerlo, porque es lo que aparece en papers y repos.

## Método: cuánto hacer a mano y cuánto delegar a la IA

Hay infinito que aprender, así que no se puede hacer todo desde cero. Pero tampoco conviene delegar todo, porque lo que la evidencia muestra es que **delegar el pensamiento** sí frena el aprendizaje:

- **Estudio de Anthropic (2026)**: ensayo aleatorizado con 52 programadores aprendiendo una librería nueva. Con IA sacaron 17 puntos menos en el quiz posterior (50% vs. 67%), con la mayor diferencia en debugging. Los que delegaron todo el código terminaron más rápido pero sacaron 39%. Los que usaron la IA para preguntar *por qué* casi no perdieron aprendizaje. ([Anthropic](https://www.anthropic.com/research/AI-assistance-coding-skills), [arXiv:2601.20245](https://arxiv.org/abs/2601.20245))
- **Bastani et al. (PNAS 2025)**: ~1.000 estudiantes de matemáticas. Con un ChatGPT sin restricciones rindieron 48% mejor en la práctica pero 17% peor en la prueba sin IA, porque la mayoría pedía la respuesta. Con un tutor que los obligaba a intentar primero, la prueba quedó igual que sin IA. ([PNAS](https://ideas.repec.org/a/nas/journl/v122y2025pe2422633122.html))
- **Enfoque top-down de fast.ai** ("whole game", de David Perkins): primero usar la herramienta completa a alto nivel y después bajar a los detalles solo donde importa, en vez de construir cada pieza antes de ver el todo. ([fast.ai](https://rachel.fast.ai/posts/2016-10-08-teaching-philosophy/))

Conclusión: la variable no es el porcentaje de código que escribes tú, sino **quién piensa**. Cada tema se trabaja en uno de tres niveles:

| Nivel | Qué significa | Cuándo |
|-------|---------------|--------|
| **Usar** | Llamar la API (`KNeighborsClassifier`, `keras.applications.ResNet50`) y saber qué hace, cuándo conviene, qué hiperparámetros importan y cómo falla | La mayoría de los temas |
| **Entender** | Poder explicar el mecanismo con papel y lápiz y predecir el resultado antes de correr | Los conceptos que reaparecen en otras áreas |
| **Construir** | Implementarlo desde cero | Solo el **núcleo** de cada módulo (uno o dos por módulo) |

Lo que ya construiste a mano (backprop, RNN, atención, transformer) es justamente el núcleo que más se reutiliza; no hace falta repetir ese nivel en todo.

**Reglas al delegar un notebook a la IA:**

1. **Predecir antes de correr**: anotar en el notebook qué resultado esperas (accuracy, forma de la curva, si va a sobreajustar). Comparar después.
2. **Explicar después de leer**: resumir con palabras propias qué hace cada celda importante. Si no puedes, preguntar *por qué* hasta poder.
3. **Debuggear primero tú**: ante un error, 15 minutos solo antes de pedir ayuda. El debugging fue lo que más se perdió en el estudio.
4. **Hacer a mano el núcleo**: escribir tú la parte marcada como núcleo en cada módulo, aunque la IA haga el resto (carga de datos, gráficos, loops).
5. **Variar algo**: cambiar un hiperparámetro o una pieza por decisión propia y explicar el efecto.

**Tutor:** la skill `/tutor` (en `.claude/skills/tutor/`) aplica estas reglas en Claude Code. Modos: `quiz`, `repaso` (espaciado, con registro en `learning/repaso.md`), `explicar`, `nucleo` (te guía a escribir el núcleo sin dártelo hecho), `revisar` y `plan`. Para el día a día también sirve el estilo de salida integrado `/output-style learning`, que deja partes del código marcadas con `TODO(human)` para que las escribas tú.

## Hecho

- [x] **Fundamentos** (`basics/01–11`): perceptrón, gradient descent, redes mono/bi/N capas, XOR en PyTorch/TF/Keras/sklearn, one-hot.
- [x] **Embeddings** (`myWord2Vec/11–15_v4`): Word2Vec, negative sampling, WikiText-103.
- [x] **Secuencias y atención** (`nlp/16–23_v3`): RNN, gradient clipping, Bahdanau, self-attention, mini transformers, teacher forcing.
- [x] **MicroLMs** (`nlp/24–26`): Andes y Ezeiza; pre-norm, fuga de datos, `<unk>`, weight tying, coseno.
- [x] **Florianópolis** (`nlp/27–29`): BPE a nivel de bytes, bits por byte, scaling (Chinchilla, Muennighoff), AdamW, bf16, benchmarks y web.

## En curso

- [ ] Florianópolis v5 (~20M, en cola).
- [ ] Biscay v1 (~38M) y Schiphol (~63M, Transformer Base). Ver el roadmap en el [README](README.md).

## Lo que falta

Orden recomendado: **A → B → C → D**, con **E** intercalado cuando haya ganas de algo liviano. **F** es opcional.

### A. Visión (`notebooks/vision/`)

Resultados en minutos.

**Núcleo a mano:** una convolución 2D en NumPy (31) y un bloque residual (32). Lo demás con capas de Keras.

| # | Notebook | Qué se aprende | Datos |
|---|----------|----------------|-------|
| 30 | `30_mlp_vs_cnn_mnist` | MLP vs. CNN en el mismo problema; por qué la convolución gana con menos parámetros | MNIST |
| 31 | `31_cnn_cifar10` | Convoluciones, pooling, campos receptivos; comparar con el MLP | CIFAR-10 |
| 32 | `32_resnet_cifar10` | Conexiones residuales, BatchNorm, data augmentation, LR schedule | CIFAR-10 |
| 33 | `33_transfer_learning` | Fine-tuning de un ResNet pre-entrenado, congelar vs. descongelar capas | Subconjunto chico (p. ej. Oxford Pets) |
| 34 | `34_vit_cifar10` | Vision Transformer: imagen → parches → el mismo transformer de Florianópolis; por qué necesita más datos que una CNN | CIFAR-10 |

**Listo cuando:** la CNN pasa ~80% en CIFAR-10, el ResNet ~90%, y sabes explicar por qué ViT rinde menos con pocos datos (sesgo inductivo).

**Papers:** LeCun et al. 1998 (LeNet) · Krizhevsky et al. 2012 (AlexNet) · Ioffe & Szegedy 2015 (BatchNorm) · He et al. 2016 (ResNet) · Dosovitskiy et al. 2021 (ViT).

### B. Generación de imágenes (`notebooks/image/`)

Numeración propia (`G01`, `G02`…). Empieza sin redes: **G01** (`G01_generar_sin_redes`) genera dígitos con píxeles independientes y con una gaussiana sobre PCA, y se puede probar en la pestaña *Imágenes* de la web. **G02** (`G02_autoencoder`) es la primera red de la rama: un autoencoder lineal hecho a mano que recupera la PCA de G01, uno con ReLU que reconstruye 2,6 veces mejor, y la prueba de que muestrear en su latente da manchas (motiva el VAE). En la web se prueban los dos: dibujas un dígito, cada uno lo reconstruye con 30 números, y se ve dónde cae en su latente de 2 dimensiones. Ruta acordada: autoencoder → VAE → GAN → difusión.

El otro gran paradigma generativo, además del autoregresivo que ya conoces.

**Núcleo a mano:** el reparametrization trick y la loss ELBO (36), y el proceso de ruido directo y el muestreo del DDPM (38). La U-Net puede venir hecha.

| # | Notebook | Qué se aprende | Datos |
|---|----------|----------------|-------|
| 35 | `35_autoencoder` | Espacio latente, compresión, reconstrucción | MNIST / Fashion-MNIST |
| 36 | `36_vae` | Reparametrization trick, ELBO, KL; muestrear e interpolar en el latente | MNIST |
| 37 | `37_dcgan` | Generador vs. discriminador, inestabilidad, mode collapse | Fashion-MNIST |
| 38 | `38_ddpm_mnist` | Difusión: ruido directo, U-Net que predice el ruido, muestreo paso a paso | MNIST |
| 38_v2 | `38_v2_ddpm_conditional` | Difusión condicionada a la clase, classifier-free guidance | MNIST |

**Listo cuando:** el DDPM genera dígitos reconocibles y sabes comparar los tres enfoques (VAE, GAN, difusión) en calidad, diversidad y estabilidad.

**Papers:** Kingma & Welling 2014 (VAE) · Goodfellow et al. 2014 (GAN) · Radford et al. 2016 (DCGAN) · Ho et al. 2020 (DDPM) · Ho & Salimans 2022 (classifier-free guidance).

### C. Aprendizaje por refuerzo (`notebooks/rl/`)

Base de RLHF. Los entornos de `gymnasium` corren en CPU.

**Núcleo a mano:** Q-learning tabular completo (40) y la loss de PPO con clipping (43). DQN y actor-critic pueden ir más delegados.

| # | Notebook | Qué se aprende | Entorno |
|---|----------|----------------|---------|
| 39 | `39_bandits` | Exploración vs. explotación, ε-greedy, UCB | Bandits sintéticos |
| 40 | `40_q_learning` | MDP, ecuación de Bellman, Q-learning tabular | FrozenLake |
| 41 | `41_dqn` | Q-learning con red: replay buffer, target network | CartPole |
| 42 | `42_reinforce_actor_critic` | Policy gradients, baseline, ventaja | CartPole |
| 43 | `43_ppo` | Clipping del ratio, GAE; el algoritmo que usa RLHF | LunarLander |

**Listo cuando:** el PPO resuelve LunarLander (recompensa ≥ 200) y sabes explicar qué es la "política" y la "recompensa" cuando el agente es un LLM.

**Referencias:** Sutton & Barto, *Reinforcement Learning: An Introduction* (libro gratis) · Mnih et al. 2015 (DQN) · Williams 1992 (REINFORCE) · Schulman et al. 2016/2017 (GAE, PPO).

### D. LLM: post-entrenamiento, inferencia e interpretabilidad (`notebooks/nlp/`)

Volver a Florianópolis/Biscay v1 y pasar de modelo base a asistente. Se ejecuta sobre los pesos que ya existen.

**Núcleo a mano:** la capa LoRA (45), la loss de DPO (46) y el KV cache (47). Son pocas líneas y aparecen en todos los LLM actuales.

| # | Notebook | Qué se aprende |
|---|----------|----------------|
| 44 | `44_sft_florianopolis` | Supervised fine-tuning con formato de instrucciones, loss solo en la respuesta, tokens especiales (ejemplos filtrados a ≤256 tokens) |
| 45 | `45_lora` | LoRA a mano: matrices de bajo rango, cuántos parámetros se entrenan vs. SFT completo |
| 46 | `46_dpo` | Preferencias (elegida vs. rechazada) sin modelo de recompensa; conecta con C |
| 47 | `47_kv_cache` | Generación con KV cache; medir tokens/s con y sin cache en CPU |
| 48 | `48_cuantizacion_int8` | Cuantización post-entrenamiento a int8, costo en bits por byte vs. velocidad en CPU |
| 49 | `49_distilacion` | Destilar Biscay v1/Florianópolis v5 en un modelo más chico con soft targets |
| 50 | `50_interpretabilidad` | Mapas de atención, probing de representaciones, buscar induction heads en los propios modelos |

**Listo cuando:** Florianópolis responde instrucciones simples y existe una versión int8 que corre más rápido en CPU con poca pérdida medida.

**Papers:** Ouyang et al. 2022 (InstructGPT) · Hu et al. 2021 (LoRA) · Rafailov et al. 2023 (DPO) · Hinton et al. 2015 (distilación) · Dettmers et al. 2022 (LLM.int8()) · Olsson et al. 2022 (induction heads).

### E. ML clásico (`notebooks/classic/`, intercalable)

Lo que más se usa en la industria con datos tabulares. Corre en CPU con `scikit-learn`.

Todo a nivel **usar**, salvo el **núcleo a mano**: k-NN (unas pocas líneas de NumPy) y un árbol de decisión simple, para ver qué hay detrás de `fit`. El objetivo del módulo es saber elegir el modelo, no implementarlos.

| # | Notebook | Qué se aprende | Datos |
|---|----------|----------------|-------|
| C01 | `C01_regresion` | Regresión lineal y logística, regularización L1/L2 | California Housing |
| C02 | `C02_validacion` | Train/val/test, validación cruzada, sesgo-varianza, métricas (precision, recall, ROC-AUC) | Breast Cancer (sklearn) |
| C03 | `C03_arboles` | Árbol de decisión, random forest, importancia de variables | Adult Income |
| C04 | `C04_gradient_boosting` | XGBoost/LightGBM, early stopping; comparar con una red en datos tabulares | Adult Income |
| C05 | `C05_no_supervisado` | k-means, PCA, t-SNE/UMAP (incluye proyectar los embeddings de Word2Vec y Florianópolis) | MNIST, embeddings propios |
| C06 | `C06_svm_kernels` | SVM, kernel trick, margen | Datasets sintéticos 2D (como `basics/plots`) |

**Listo cuando:** sabes elegir entre gradient boosting y una red para un problema tabular y justificarlo con validación cruzada.

**Referencias:** James et al., *An Introduction to Statistical Learning* (libro gratis) · Chen & Guestrin 2016 (XGBoost).

### F. Opcionales

Para cuando A–E estén hechos, según interés:

- **Series de tiempo**: ARIMA vs. LSTM vs. transformer en datos reales (por ejemplo, consumo eléctrico).
- **Redes de grafos (GNN)**: GCN sobre Cora con PyTorch Geometric.
- **Sistemas de recomendación**: factorización de matrices sobre MovieLens.
- **ML probabilístico**: regresión bayesiana, procesos gaussianos, incertidumbre.
- **Multimodal**: un CLIP chico que una el ViT del módulo A con un encoder de texto.

## Cómo se ve el mapa

```
basics ─ embeddings ─ RNN/atención ─ MicroLMs ─ Florianópolis ─ Biscay ─ Schiphol
                                                     │
                          A visión ─ B generativos ─ C RL ─ D post-entrenamiento LLM
                                                     │
                                      E ML clásico (en paralelo) · F opcionales
```
