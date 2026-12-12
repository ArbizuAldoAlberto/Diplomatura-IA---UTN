# TPI — Módulo 2: Deep Learning (Planta Inteligente de Clasificación de Frutas)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArbizuAldoAlberto/Diplomatura-IA---UTN/blob/feat/tpi-deep-learning/TPI/TPI_Aldo_Arbizu.ipynb)

Trabajo Práctico Integrador de la **Diplomatura en Inteligencia Artificial y Deep Learning (UTN — CRUB Bolívar — Programa Puentes)**.  
**Alumno:** Aldo Alberto Arbizu.

---

## Arquitectura del Flujo End-to-End

```mermaid
flowchart LR
    A["Etapa 1: Perceptrón NumPy\n(Humedad + Tiempo depósito)"] --> E["evaluar_lote()\nDictamen Operativo"]
    B["Etapa 2: MobileNetV2\n(Inspección visual de frutas)"] --> E
    C["Etapa 3: Red Densa Keras\n(4 sensores -> 3 calidades)"] --> E
    D["Etapa 4: Robertuito NLP\n(Sentimiento de reportes)"] --> E
    E --> F["APROBADO / REVISIÓN MANUAL / DESCARTE"]
```

---

## Archivos de esta carpeta

- [`TPI_Aldo_Arbizu.ipynb`](TPI_Aldo_Arbizu.ipynb): Notebook completo, comentado y reproducible con las 4 etapas obligatorias, experimento comparativo en Etapa 3 e integración end-to-end.
- [`GUIA_DEFENSA.md`](GUIA_DEFENSA.md): Guía de estudio de 10 minutos con decisiones técnicas, lectura de métricas y preguntas frecuentes de defensa oral.
- [`assets/`](assets/): 3 imágenes livianas (<25 KB c/u, libres de derechos) utilizadas en la Etapa 2 (`manzana.jpg`, `banana.jpg`, `naranja.jpg`), con fallback automático desde GitHub/Wikimedia si se corre suelto en Colab.

---

## Cómo ejecutar

### Opción 1: Google Colab (recomendada)
1. Hacer clic en el botón **Open in Colab** de arriba.
2. Ir a **Entorno de ejecución → Ejecutar todas** (`Ctrl + F9`).
3. El notebook instala automáticamente solo lo faltante (`transformers`), descarga las imágenes con fallback y ejecuta las 4 etapas + integración sin intervención manual.

### Opción 2: Entorno local
```bash
pip install numpy matplotlib pillow tensorflow transformers torch jupyter
jupyter notebook TPI_Aldo_Arbizu.ipynb
```
