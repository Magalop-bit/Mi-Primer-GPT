# Mi Primer GPT 🧠

Material del taller **"Mi Primer GPT"**, impartido por **Marcos Galván López** en el marco de la **4ta Escuela de Verano en Ciencias Cognitivas Computacionales y Procesamiento de Lenguaje Natural**.

---

## Descripción

Este taller recorre el camino desde un modelo de lenguaje minimalista hasta una arquitectura equivalente a GPT-2, construyendo cada componente desde cero en PyTorch. El enfoque es incremental, así que en cada notebook introduce **exactamente una mejora** sobre la versión anterior, de modo que cada decisión de diseño quede justificada antes de implementarse.

El dataset de entrenamiento es el clásico **Tiny Shakespeare** (modelado a nivel de caracteres) y la referencia técnica principal es la serie de Andrej Karpathy *"Let's build GPT: from scratch, in code, spelled out"*.

---

## Estructura del repositorio

```
Mi-Primer-GPT/
│
├── data/                        # Tiny Shakespeare dataset
├── imgs/                        # Imágenes y figuras de apoyo
├── bigram/                      # Scripts auxiliares
│
├── bigram.ipynb                 # v0 — Modelo Bigram vanilla
├── bigram_to_gpt2_1.ipynb       # v1 — Promedio bag-of-words (contexto sin atención)
└── bigram_to_gpt2_2.ipynb       # v2 — Self-Attention de una sola cabeza
```

---

## Progresión de notebooks

Cada notebook es completamente autocontenido: incluye la descarga del dataset, la configuración de hiperparámetros, el data loader y el ciclo de entrenamiento.

| Versión | Archivo | Concepto central | Limitación que motiva el siguiente paso |
|---------|---------|-----------------|----------------------------------------|
| v0 | `bigram.ipynb` | Modelo Bigram vanilla | Solo usa el token inmediatamente anterior; ignora todo el contexto pasado |
| v1 | `bigram_to_gpt2_1.ipynb` | Promedio de embeddings (bag-of-words) | El promedio trata todos los tokens pasados por igual; no hay noción de relevancia |
| v2 | `bigram_to_gpt2_2.ipynb` | Self-Attention de una cabeza con escalado | Una sola cabeza limita la capacidad de capturar múltiples tipos de relaciones |

> Cada notebook cierra con una sección *"¿Qué limitación queda?"* que motiva el siguiente paso en la secuencia.

---

## Requisitos

```bash
pip install torch numpy matplotlib jupyter
```

Se recomienda Python ≥ 3.9 y PyTorch ≥ 2.0. El entrenamiento es viable en CPU para fines didácticos, aunque una GPU acelera significativamente los experimentos.

---

## Contexto académico

Este material fue desarrollado para la **4.ª Escuela de Verano en Ciencias Cognitivas Computacionales y Procesamiento de Lenguaje Natural**, un espacio formativo orientado a estudiantes con formación en ciencias cognitivas, lingüística y áreas afines que buscan adentrarse en los fundamentos técnicos del procesamiento del lenguaje natural.

El taller está diseñado para participantes con conocimientos básicos de Python y álgebra lineal, sin requerir experiencia previa en redes neuronales o aprendizaje profundo.

---

## Sobre el instructor

**Marcos Galván López**  
Estudiante e investigador especializado en Machine Learning probabilístico, razonamiento e inteligencia artificial neurosimbólica.  
🔗 [github.com/Magalop-bit](https://github.com/Magalop-bit)

---

## Referencia principal

Karpathy, A. (2023). *Let's build GPT: from scratch, in code, spelled out.*  
📺 [youtube.com/watch?v=kCc8FmEb1nY](https://www.youtube.com/watch?v=kCc8FmEb1nY)

---

## Licencia

Este material es de uso libre con fines educativos y de investigación.
