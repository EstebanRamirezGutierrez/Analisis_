# 🧠 NLP – Análisis de Sentimientos con Backpropagation

Sistema de análisis de sentimientos en reseñas de películas usando redes neuronales artificiales entrenadas con backpropagation sobre el dataset **IMDB (50.000 reseñas)**. Compara dos arquitecturas MLP e incluye visualización de palabras clave influyentes.

> **CORHUILA – Ingeniería de Sistemas | Inteligencia Artificial 2026**  
> Autor: Johan Esteban Ramírez Gutiérrez

---

## ✨ Funcionalidades

| # | Función | Descripción |
|---|---|---|
| 1 | **Comparador de modelos** | Entrena y compara Modelo A (MLP Simple) vs Modelo B (MLP Profundo) con curvas de accuracy y loss por época |
| 2 | **Palabras clave resaltadas** | Identifica qué palabras impulsan la predicción hacia positivo (verde) o negativo (rojo) mediante ablación |
| 3 | **Historial de predicciones** | Guarda las últimas 20 predicciones de la sesión con hora, texto y resultado de ambos modelos |
| 4 | **Métricas detalladas** | Muestra F1 Score, Precision, Recall, Accuracy y Matriz de Confusión para cada modelo |

---

## 🏗️ Arquitecturas de los Modelos

### Modelo A – MLP Simple (Baseline)
```
Embedding(10000, 16) → GlobalAveragePooling1D → Dense(16, relu) → Dense(1, sigmoid)
```

### Modelo B – MLP Profundo (Enhanced)
```
Embedding(10000, 32) → GlobalAveragePooling1D → Dense(64, relu) → Dropout(0.3) → Dense(32, relu) → Dense(1, sigmoid)
```

Ambos modelos son entrenados con:
- **Optimizador:** Adam
- **Función de pérdida:** Binary Crossentropy
- **Dataset:** IMDB (20.000 reseñas entrenamiento / 5.000 prueba)
- **Longitud máxima:** 200 tokens por reseña

---

## 🛠️ Stack Tecnológico

| Capa | Tecnología |
|---|---|
| Backend | Python 3.11 + Flask 3.0 |
| IA / ML | TensorFlow 2.16 + Keras |
| Métricas | scikit-learn |
| Frontend | HTML + Tailwind CSS + Chart.js |
| Contenedor | Docker |

---

## 📁 Estructura del Proyecto

```
nlp-sentimientos/
├── app.py                  # Backend Flask + modelos TensorFlow
├── requirements.txt        # Dependencias Python
├── Dockerfile              # Imagen Docker
└── templates/
    └── index.html          # Interfaz web (SPA)
```

---

## 🚀 Instalación y Ejecución

### Opción 1 – Con Docker (recomendado)

```bash
# Clonar el repositorio
git clone https://github.com/CrazylWoSiTo/Taller_IA.git
cd Taller_IA

# Construir la imagen
docker build -t nlp-sentimientos .

# Ejecutar el contenedor
docker run -p 3003:3003 nlp-sentimientos
```

Abrir en el navegador: `http://localhost:3003/nlp-sentimientos/`

---

### Opción 2 – Sin Docker

```bash
# Clonar el repositorio
git clone https://github.com/CrazylWoSiTo/Taller_IA.git
cd Taller_IA

# Instalar dependencias
pip install -r requirements.txt

# Ejecutar
python app.py
```

Abrir en el navegador: `http://localhost:3003/nlp-sentimientos/`

---

## 📖 Cómo Usar la Aplicación

### 1. Entrenar los modelos
- Ajusta el número de épocas (2–15) con el slider
- Haz clic en **"▶ Entrenar Modelos"**
- El entrenamiento tarda aproximadamente **2–3 minutos**
- Se muestran automáticamente las curvas de accuracy/loss y las métricas

### 2. Analizar un texto
- Escribe una reseña de película **en inglés** en el área de texto
- O usa los botones **"Ejemplo Positivo"** / **"Ejemplo Negativo"**
- Haz clic en **"🔍 Analizar Sentimiento"**
- Se muestra el resultado de ambos modelos con porcentaje de confianza
- Las palabras se colorean según su influencia en la predicción

### 3. Revisar el historial
- La sección inferior muestra las últimas 20 predicciones
- Haz clic en **"🗑 Limpiar"** para reiniciar el historial

> ⚠️ El modelo fue entrenado con reseñas en **inglés**. El análisis de texto en español no producirá resultados confiables.

---

## 🔌 API REST

| Método | Endpoint | Descripción |
|---|---|---|
| `GET` | `/nlp-sentimientos/` | Página principal |
| `POST` | `/nlp-sentimientos/train` | Inicia el entrenamiento en background |
| `GET` | `/nlp-sentimientos/train-status` | Consulta el estado del entrenamiento |
| `POST` | `/nlp-sentimientos/predict` | Predice el sentimiento de un texto |
| `GET` | `/nlp-sentimientos/history` | Obtiene el historial de predicciones |
| `DELETE` | `/nlp-sentimientos/history` | Limpia el historial |

### Ejemplo – Predicción

**Request:**
```bash
curl -X POST http://localhost:3003/nlp-sentimientos/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This movie was absolutely wonderful and amazing!"}'
```

**Response:**
```json
{
  "text": "This movie was absolutely wonderful and amazing!",
  "simple": { "label": "POSITIVO", "confidence": 0.94 },
  "deep":   { "label": "POSITIVO", "confidence": 0.97 },
  "words": [
    { "word": "wonderful", "score": 0.045, "delta": 0.045 },
    { "word": "amazing",   "score": 0.038, "delta": 0.038 }
  ],
  "timestamp": "00:15:42"
}
```

---

## ⚙️ Funcionamiento Interno – Backpropagation

1. **Tokenización:** El texto se convierte a minúsculas y cada palabra se mapea a su índice en el vocabulario IMDB (10.000 palabras más frecuentes).
2. **Padding:** La secuencia de índices se ajusta a exactamente 200 tokens (recorte o relleno con ceros).
3. **Forward Pass:** Los tokens pasan por Embedding → AvgPool → Dense(s) → Sigmoid, generando una probabilidad entre 0 y 1.
4. **Backward Pass:** Se calcula el error con Binary Crossentropy y los gradientes se propagan hacia atrás actualizando todos los pesos con Adam.
5. **Ablación:** Para identificar palabras clave, se elimina cada palabra individualmente y se mide el cambio en la predicción.

---

## 📊 Resultados Típicos (5 épocas, IMDB)

| Métrica | Modelo A (Simple) | Modelo B (Profundo) |
|---|---|---|
| Accuracy | ~85% | ~87% |
| F1 Score | ~0.853 | ~0.871 |
| Precision | ~0.847 | ~0.868 |
| Recall | ~0.860 | ~0.875 |

---

## 📚 Referencias

- Maas et al. (2011). *Learning word vectors for sentiment analysis*. ACL.
- Goodfellow et al. (2016). *Deep Learning*. MIT Press.
- Chollet, F. (2021). *Deep Learning with Python* (2nd ed.). Manning.
- Kingma & Ba (2015). *Adam: A method for stochastic optimization*. ICLR.

---

## 📝 Licencia

Proyecto académico – CORHUILA 2026. Uso educativo.
