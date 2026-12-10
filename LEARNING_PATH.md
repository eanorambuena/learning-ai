# Learning path

El objetivo del repo es **aprender IA**, no solo LLM. Hasta ahora el camino fue de las redes desde cero hasta el pre-entrenamiento de modelos de lenguaje chicos. Este documento ordena lo que viene, para cubrir las áreas que quedaron afuera.

**Restricciones:** sin presupuesto para GPUs. Todo tiene que correr en la RTX 3060 Laptop (6 GB, ~3.5 GB usables por TF, WSL2), en CPU o en Colab gratis.

**Convenciones:**

- La numeración de notebooks sigue la global del repo (desde el 30) y las versiones van con `_v2`, `_v3`.
- Cada área tiene su carpeta en `notebooks/`.
- El ML clásico usa numeración propia porque se intercala.
- Desde el módulo A en adelante el framework es **PyTorch**: la mayoría de la investigación y de los repos abiertos lo usa. TF/Keras se mantiene en la familia de LLM.

## Hecho

- [x] **Fundamentos** (`basics/01–11`): perceptrón, gradient descent, redes mono/bi/N capas, XOR en PyTorch/TF/Keras/sklearn, one-hot.
- [x] **Embeddings** (`myWord2Vec/11–15_v4`): Word2Vec, negative sampling, WikiText-103.
- [x] **Secuencias y atención** (`nlp/16–23_v3`): RNN, gradient clipping, Bahdanau, self-attention, mini transformers, teacher forcing.
- [x] **MicroLMs** (`nlp/24–26`): Santiago y Ezeiza; pre-norm, fuga de datos, `<unk>`, weight tying, coseno.
- [x] **Florianópolis** (`nlp/27–29`): BPE a nivel de bytes, bits por byte, scaling (Chinchilla, Muennighoff), AdamW, bf16, benchmarks y web.

## En curso

- [ ] Florianópolis v5 (~20M, en cola).
- [ ] Schipol (~38M) y Eindhoven (~63M, Transformer Base). Ver el roadmap en el [README](README.md).

## Lo que falta

Orden recomendado: **A → B → C → D**, con **E** intercalado cuando haya ganas de algo liviano. **F** es opcional.

### A. PyTorch y visión (`notebooks/vision/`)

Cambiar de área y de framework a la vez, con resultados en minutos.

| # | Notebook | Qué se aprende | Datos |
|---|----------|----------------|-------|
| 30 | `30_mlp_mnist_pytorch` | Loop de entrenamiento a mano en PyTorch (`Dataset`, `DataLoader`, `nn.Module`, `optimizer.step()`), sin Keras que lo esconda | MNIST |
| 31 | `31_cnn_cifar10` | Convoluciones, pooling, campos receptivos; comparar con el MLP | CIFAR-10 |
| 32 | `32_resnet_cifar10` | Conexiones residuales, BatchNorm, data augmentation, LR schedule | CIFAR-10 |
| 33 | `33_transfer_learning` | Fine-tuning de un ResNet pre-entrenado, congelar vs. descongelar capas | Subconjunto chico (p. ej. Oxford Pets) |
| 34 | `34_vit_cifar10` | Vision Transformer: imagen → parches → el mismo transformer de Florianópolis; por qué necesita más datos que una CNN | CIFAR-10 |

**Listo cuando:** la CNN pasa ~80% en CIFAR-10, el ResNet ~90%, y sabes explicar por qué ViT rinde menos con pocos datos (sesgo inductivo).

**Papers:** LeCun et al. 1998 (LeNet) · Krizhevsky et al. 2012 (AlexNet) · Ioffe & Szegedy 2015 (BatchNorm) · He et al. 2016 (ResNet) · Dosovitskiy et al. 2021 (ViT).

### B. Modelos generativos (`notebooks/generative/`)

El otro gran paradigma generativo, además del autoregresivo que ya conoces.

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

Volver a Florianópolis/Schipol y pasar de modelo base a asistente. Se ejecuta sobre los pesos que ya existen.

| # | Notebook | Qué se aprende |
|---|----------|----------------|
| 44 | `44_sft_florianopolis` | Supervised fine-tuning con formato de instrucciones, loss solo en la respuesta, tokens especiales (ejemplos filtrados a ≤256 tokens) |
| 45 | `45_lora` | LoRA a mano: matrices de bajo rango, cuántos parámetros se entrenan vs. SFT completo |
| 46 | `46_dpo` | Preferencias (elegida vs. rechazada) sin modelo de recompensa; conecta con C |
| 47 | `47_kv_cache` | Generación con KV cache; medir tokens/s con y sin cache en CPU |
| 48 | `48_cuantizacion_int8` | Cuantización post-entrenamiento a int8, costo en bits por byte vs. velocidad en CPU |
| 49 | `49_distilacion` | Destilar Schipol/Florianópolis v5 en un modelo más chico con soft targets |
| 50 | `50_interpretabilidad` | Mapas de atención, probing de representaciones, buscar induction heads en los propios modelos |

**Listo cuando:** Florianópolis responde instrucciones simples y existe una versión int8 que corre más rápido en CPU con poca pérdida medida.

**Papers:** Ouyang et al. 2022 (InstructGPT) · Hu et al. 2021 (LoRA) · Rafailov et al. 2023 (DPO) · Hinton et al. 2015 (distilación) · Dettmers et al. 2022 (LLM.int8()) · Olsson et al. 2022 (induction heads).

### E. ML clásico (`notebooks/classic/`, intercalable)

Lo que más se usa en la industria con datos tabulares. Corre en CPU con `scikit-learn`.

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
basics ─ embeddings ─ RNN/atención ─ MicroLMs ─ Florianópolis ─ Schipol ─ Eindhoven
                                                     │
                          A visión (PyTorch) ─ B generativos ─ C RL ─ D post-entrenamiento LLM
                                                     │
                                      E ML clásico (en paralelo) · F opcionales
```
