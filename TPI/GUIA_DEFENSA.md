# Guía de Defensa Oral — TPI Módulo 2: Deep Learning

**Alumno:** Aldo Alberto Arbizu  
**Institución:** UTN — CRUB Bolívar — Programa Puentes  
**Notebook:** `TPI_Aldo_Arbizu.ipynb`

---

## 1. Resumen Ejecutivo (para explicar en 2 minutos)

Construimos un **sistema inteligente de control de calidad y análisis de reportes para una planta de clasificación de frutas**, integrando en un solo notebook reproducible **cuatro paradigmas de Deep Learning** vistos en la diplomatura:

1. **Etapa 1 (Perceptrón desde cero con `numpy`):** evalúa humedad y tiempo en depósito para alertar si un lote requiere revisión manual (`0 = Aprobado`, `1 = Revisar`).
2. **Etapa 2 (Visión por Computadora con `MobileNetV2`):** inspecciona imágenes reales de frutas (`manzana`, `banana`, `naranja`) usando un modelo preentrenado en ImageNet y muestra el Top-3 de predicciones con su confianza.
3. **Etapa 3 (Red Densa en `tensorflow.keras`):** clasifica 4 sensores (`[peso, firmeza, color, temperatura]`) en 3 estados (`Óptimo`, `Maduración rápida`, `Descarte`). Además del dataset aleatorio pedido en la consigna, incluimos un **experimento comparativo** con relación física real para demostrar cómo aprende la misma arquitectura.
4. **Etapa 4 (NLP con `transformers`):** analiza reportes escritos en español con `pysentimiento/robertuito-sentiment-analysis` (positivo, negativo, neutro + un caso borde mixto).
5. **Cierre End-to-End (`evaluar_lote`):** combina las 4 salidas en un dictamen operativo único (`APROBADO`, `REVISIÓN MANUAL` o `DESCARTE`).

---

## 2. Tabla de Decisiones Técnicas

| Decisión | Alternativas consideradas | Por qué elegimos esta opción |
|---|---|---|
| **Perceptrón con sigmoide y regla delta en NumPy (Etapa 1)** | Usar `scikit-learn` (`LogisticRegression`) | La consigna exige **solo `numpy`** para comprender la matemática interna ($z = w \cdot x + b$, sigmoide y actualización de pesos). |
| **`MobileNetV2(weights='imagenet')` en Keras (Etapa 2)** | `YOLOv8-cls` (`ultralytics`) o entrenar CNN desde cero | Alineado 100% con `Clase_4`, liviano, rápido en CPU/GPU y sin instalar dependencias pesadas extra. |
| **Imágenes en `TPI/assets/` + fallback automático** | Depender solo de URLs externas o subir manualmente en Colab | Garantiza ejecución sin fallos (`Ejecutar todas`) tanto en local como en Google Colab. |
| **Experimento comparativo en Etapa 3 (3A + 3B)** | Entrenar solo con el dataset aleatorio | Cumple al 100% la consigna (3A) y además demuestra visualmente que el `loss` de $\approx 1.10$ en 3A se debe a la aleatoriedad de etiquetas y no a un fallo de la red (3B). |
| **`framework="pt"` en `pipeline` de `transformers` (Etapa 4)** | Dejar auto-detección de backend | Evita conflictos conocidos en Google Colab entre Keras 3 / TensorFlow y Hugging Face Transformers. |
| **Semilla fija (`SEED = 42`)** | Sin semilla | Garantiza reproducibilidad de pesos iniciales, datasets sintéticos y resultados en cada corrida. |

---

## 3. Cómo Leer los Resultados y Gráficos

- **Etapa 1 (validada localmente):** alcanzó **100% de precisión** (10/10 lotes), con MSE bajando de `0.2298` a `0.0060`. Los pesos aprendidos (`w1 = 6.81`, `w2 = 5.29`, `b = -5.90`) muestran que tanto la humedad como el tiempo empujan hacia `Revisar (1)`, y la frontera 2D separa limpiamente ambas clases.
- **Etapa 2 (en Colab):** cada imagen entra con forma `(1, 224, 224, 3)` preprocesada a `[-1, 1]` con `preprocess_input`. El gráfico horizontal muestra el Top-3 de las 1.000 clases de ImageNet.
- **Etapa 3 (en Colab):**
  - En **3A (aleatorio)**, el `loss` se queda cerca de $\ln(3) \approx 1.10$ porque no hay patrón real que aprender.
  - En **3B (señal física)**, la misma red reduce claramente el `loss` por debajo de `1.10` y clasifica el vector de prueba de forma coherente.
- **Etapa 4 (en Colab):** `robertuito` clasifica con alta certeza los 3 reportes obligatorios (`POS`, `NEG`, `NEU`) y expone en el 4.º caso (mixto) la limitación de reducir un comentario con producto bueno + empaque roto a una sola etiqueta.

---

## 4. Preguntas Difíciles que Puede Hacer el Docente (y Respuestas Breves)

1. **¿Por qué en la Etapa 3 con el dataset aleatorio el `loss` no baja de ~1.10? ¿Está mal entrenada la red?**
   > No, es el comportamiento matemático esperado. Con 3 clases equiprobables y etiquetas al azar, la mejor estrategia teórica es predecir $1/3$ para cada clase, cuya entropía cruzada es $-\ln(1/3) = \ln(3) \approx 1.0986$. Por eso agregué el experimento 3B con señal física real, donde la misma arquitectura sí reduce el `loss`.

2. **¿Por qué usaste `sparse_categorical_crossentropy` en lugar de `categorical_crossentropy`?**
   > Porque nuestras etiquetas son enteros (`0, 1, 2`) y no vectores *one-hot* (`[1,0,0]`, `[0,1,0]`, `[0,0,1]`). `sparse_categorical_crossentropy` evita tener que convertir las etiquetas manualmente.

3. **¿Qué hace exactamente `Dropout(0.2)` en la Etapa 3?**
   > Durante el entrenamiento apaga aleatoriamente el 20% de las neuronas de la capa oculta en cada paso. Eso impide que la red memorice el ruido y reduce el *overfitting*. En inferencia (`predict`), Dropout se desactiva automáticamente.

4. **¿Por qué hay que llamar a `preprocess_input` antes de pasar una imagen a `MobileNetV2`?**
   > Porque `MobileNetV2` fue preentrenado en ImageNet con píxeles escalados al rango `[-1, 1]`. Si le pasáramos píxeles crudos `[0, 255]`, las activaciones se saturarían y las predicciones perderían precisión.

5. **¿Por qué en la Etapa 2 una manzana roja puede clasificarse como `Granny_Smith` o `pomegranate`?**
   > Por la granularidad de ImageNet: sus 1.000 clases no tienen una categoría genérica `"apple"`, sino variedades específicas como `Granny_Smith`. Para una planta real, congelaríamos la base de `MobileNetV2` y haríamos *Transfer Learning / Fine-Tuning* con nuestras propias clases.

6. **¿Por qué un perceptrón simple (Etapa 1) funciona acá, pero no serviría para cualquier problema?**
   > Porque un perceptrón de una sola capa solo puede trazar una **frontera lineal** (una recta en 2D). Nuestro problema de depósito es linealmente separable; si hubiera patrones no lineales (como XOR o imágenes), necesitamos capas ocultas con activaciones no lineales (`ReLU`), como en las Etapas 2 y 3.

7. **¿Qué limitación muestra el caso borde de la Etapa 4 y cómo se resolvería en producción?**
   > Un modelo de sentimiento global asigna una sola etiqueta a toda la frase, mezclando opiniones opuestas (*fruta buena* vs. *empaque roto*). En producción se usaría *Aspect-Based Sentiment Analysis* (ABSA) o clasificación multi-etiqueta por área (Calidad vs. Logística).
