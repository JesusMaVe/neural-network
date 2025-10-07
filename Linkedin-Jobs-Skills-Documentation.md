# Documentación: Análisis Predictivo de Salarios en LinkedIn Jobs

## 📋 Índice

1. [Introducción](#introducción)
2. [Objetivo del Proyecto](#objetivo-del-proyecto)
3. [Dataset](#dataset)
4. [Conceptos Clave](#conceptos-clave)
5. [Estructura del Programa](#estructura-del-programa)
6. [Funciones Principales](#funciones-principales)
7. [Modelos de Machine Learning](#modelos-de-machine-learning)
8. [Métricas de Evaluación](#métricas-de-evaluación)
9. [Resultados y Conclusiones](#resultados-y-conclusiones)

---

## 🎯 Introducción

Este proyecto realiza un **análisis predictivo de rangos salariales** basándose en 1.3 millones de ofertas de trabajo extraídas de LinkedIn en 2024. Utiliza técnicas de Machine Learning para predecir salarios en función de características como habilidades requeridas, ubicación geográfica, nivel de experiencia y tipo de trabajo.

---

## 🎯 Objetivo del Proyecto

Desarrollar modelos predictivos que estimen rangos salariales para ofertas de trabajo considerando:

- **Skills requeridas**: Habilidades técnicas y blandas
- **Ubicación del trabajo**: Ciudad/Estado
- **Nivel de experiencia**: Associate, Mid Senior, etc.
- **Tipo de trabajo**: Onsite, Remote, Hybrid

---

## 📊 Dataset

### Archivos CSV utilizados

El proyecto utiliza tres datasets principales:

1. **`linkedin_job_postings.csv`**
   - Información general de las ofertas de trabajo
   - Columnas: job_link, job_title, company, job_location, job_level, job_type, etc.

2. **`job_skills.csv`**
   - Habilidades requeridas para cada trabajo
   - Columnas: job_link, job_skills

3. **`job_summary.csv`**
   - Descripción detallada de cada oferta
   - Columnas: job_link, job_summary

### Características del Dataset

- **Tamaño**: 1.3 millones de registros
- **Fuente**: LinkedIn (año 2024)
- **Formato**: CSV con encabezados
- **Integración**: Los tres datasets se combinan usando `job_link` como clave

---

## 🧠 Conceptos Clave

### 1. **Expresiones Regulares (Regex)**

Las expresiones regulares son patrones de búsqueda de texto que permiten extraer información específica de cadenas de caracteres.

**Uso en el proyecto**: Extracción de información salarial de las descripciones de trabajo.

**Ejemplo**:
```python
r'\$\s?(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s?(?:-|to)\s?\$?\s?(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)'
```
Este patrón identifica rangos salariales como: "$50,000 - $70,000"

### 2. **Feature Engineering**

Proceso de transformar datos crudos en características (features) que los modelos de ML puedan utilizar.

**Técnicas aplicadas**:
- **Label Encoding**: Convertir categorías en números
- **One-Hot Encoding**: Crear variables binarias para skills
- **Extracción de características**: Número de skills, estado desde ubicación

### 3. **Normalización de Datos**

Proceso de escalar las variables numéricas a un rango común (típicamente 0-1 o media 0 y desviación estándar 1).

**Método utilizado**: `StandardScaler` de sklearn
- Transforma cada feature para tener media = 0 y desviación estándar = 1
- Mejora el rendimiento de los modelos y acelera el entrenamiento

### 4. **Regresión**

Tipo de problema de Machine Learning donde se predice un valor numérico continuo (en este caso, el salario).

**Diferencia con clasificación**: En clasificación se predicen categorías; en regresión se predicen números.

### 5. **Overfitting y Underfitting**

- **Overfitting**: El modelo memoriza los datos de entrenamiento pero no generaliza bien
- **Underfitting**: El modelo es demasiado simple y no captura los patrones

**Técnicas de prevención usadas**:
- División train/test (80/20)
- Dropout en la red neuronal
- Early Stopping
- Validación cruzada

### 6. **Ensemble Learning**

Técnica que combina múltiples modelos para mejorar el rendimiento.

**Modelo usado**: Random Forest (conjunto de árboles de decisión)

---

## 🏗️ Estructura del Programa

### Paso 1: Carga de Datos

```python
df_jobs = pd.read_csv('linkedin_job_postings.csv')
df_skills = pd.read_csv('job_skills.csv')
df_summary = pd.read_csv('job_summary.csv')

# Combinar los tres datasets
df = df_jobs.merge(df_skills, on='job_link', how='left')
df = df.merge(df_summary, on='job_link', how='left')
```

**Concepto**: `merge()` realiza una operación JOIN similar a SQL, combinando DataFrames usando una columna común.

### Paso 2: Extracción de Información Salarial

Se utiliza la función `extract_salary()` para extraer salarios de las descripciones de trabajo.

### Paso 3: Análisis Exploratorio de Datos (EDA)

- Visualización de distribución de salarios
- Análisis de salarios por nivel de experiencia
- Análisis de salarios por tipo de trabajo
- Identificación de top skills más demandadas

### Paso 4: Preparación de Features

- Codificación de variables categóricas
- Creación de features de skills
- One-hot encoding de top 20 skills

### Paso 5: División y Normalización

- División train/test (80/20)
- Normalización con StandardScaler

### Paso 6-7: Entrenamiento de Modelos

- Modelo 1: Random Forest Regressor
- Modelo 2: Red Neuronal (Keras)

### Paso 8: Evaluación y Predicción

- Cálculo de métricas
- Visualización de predicciones
- Función de predicción personalizada

### Paso 9: Análisis Avanzado

- Análisis por ubicación geográfica
- Análisis por skills más valiosas

---

## 🔧 Funciones Principales

### Función 1: `extract_salary(text)`

**Propósito**: Extraer información salarial de texto usando expresiones regulares.

**Parámetros**:
- `text` (str): Texto que contiene información salarial

**Retorna**:
- `float`: Salario promedio si se encuentra un rango, o valor único
- `None`: Si no se encuentra información salarial

**Lógica**:
1. Verifica si el texto es válido (no nulo)
2. Define tres patrones de búsqueda:
   - Rango: "$50,000 - $70,000"
   - Valor único con símbolo: "$50,000"
   - Valor en miles: "50k"
3. Busca coincidencias con cada patrón
4. Si encuentra un rango, calcula el promedio
5. Si encuentra un valor único, lo retorna (convirtiendo "k" a miles si es necesario)

**Ejemplo de uso**:
```python
salary = extract_salary("Salary: $60,000 - $80,000 per year")
# Retorna: 70000.0
```

**Conceptos aplicados**:
- **Regex groups**: `match.group(1)` extrae el primer grupo de captura
- **Manejo de strings**: `replace(',', '')` elimina comas de números
- **Conversión de tipos**: `float()` convierte string a número

---

### Función 2: `predict_salary(job_level, job_type, state, skills_list, model_type='rf')`

**Propósito**: Predecir el salario de una oferta de trabajo basándose en sus características.

**Parámetros**:
- `job_level` (str): Nivel de experiencia ('Associate', 'Mid senior', etc.)
- `job_type` (str): Tipo de trabajo ('Onsite', 'Remote', 'Hybrid')
- `state` (str): Estado o ubicación (ej: 'CA', 'NY', 'TX')
- `skills_list` (list): Lista de habilidades requeridas
- `model_type` (str): Tipo de modelo ('rf' para Random Forest, 'nn' para Red Neuronal)

**Retorna**:
- `float`: Salario predicho en dólares
- `None`: Si hay un error en la creación de features

**Lógica detallada**:

1. **Codificación de job_level**:
   ```python
   features.append(le_level.transform([job_level])[0])
   ```
   Convierte el nivel del trabajo en un número usando el LabelEncoder entrenado previamente.

2. **Codificación de job_type**:
   ```python
   features.append(le_type.transform([job_type])[0])
   ```
   Similar al anterior, codifica el tipo de trabajo.

3. **Codificación de estado**:
   ```python
   features.append(le_state.transform([state])[0])
   ```
   Convierte el estado en un valor numérico.

4. **Conteo de skills**:
   ```python
   features.append(len(skills_list))
   ```
   Cuenta cuántas habilidades se requieren.

5. **One-hot encoding de top 20 skills**:
   ```python
   for skill in top_20_skills:
       features.append(1 if skill.lower() in [s.lower() for s in skills_list] else 0)
   ```
   Para cada skill del top 20, crea una variable binaria (1 si está presente, 0 si no).

6. **Normalización**:
   ```python
   X_pred_scaled = scaler.transform(X_pred)
   ```
   Aplica la misma normalización usada en el entrenamiento.

7. **Predicción**:
   ```python
   if model_type == 'rf':
       prediction = rf_model.predict(X_pred_scaled)[0]
   else:
       prediction = model.predict(X_pred_scaled, verbose=0)[0][0]
   ```
   Usa el modelo seleccionado para hacer la predicción.

**Ejemplo de uso**:
```python
salary = predict_salary(
    job_level='Mid senior',
    job_type='Remote',
    state='NY',
    skills_list=['Python', 'Machine Learning', 'SQL'],
    model_type='rf'
)
print(f"Salario predicho: ${salary:,.2f}")
```

**Conceptos aplicados**:
- **Label Encoding**: Transformación de categorías a números
- **Feature Engineering**: Construcción del vector de características
- **Try-except**: Manejo de errores para valores no encontrados
- **Normalización**: Aplicación del scaler entrenado

---

## 🤖 Modelos de Machine Learning

### Modelo 1: Random Forest Regressor

**¿Qué es Random Forest?**

Random Forest es un algoritmo de ensemble learning que combina múltiples árboles de decisión para hacer predicciones más robustas.

**Funcionamiento**:
1. Crea múltiples árboles de decisión (100 en este caso)
2. Cada árbol se entrena con una muestra aleatoria de datos
3. Cada árbol hace su predicción independiente
4. La predicción final es el promedio de todos los árboles

**Configuración utilizada**:
```python
RandomForestRegressor(
    n_estimators=100,    # Número de árboles
    max_depth=15,        # Profundidad máxima de cada árbol
    random_state=42,     # Semilla para reproducibilidad
    n_jobs=-1            # Usar todos los cores de CPU
)
```

**Ventajas**:
- ✅ Robusto ante overfitting
- ✅ Maneja bien features no lineales
- ✅ Proporciona feature importance (importancia de variables)
- ✅ No requiere normalización de datos (pero la usamos de todos modos)

**Desventajas**:
- ❌ Puede ser lento con muchos árboles
- ❌ Ocupa más memoria
- ❌ Menos interpretable que un árbol único

**Concepto: Feature Importance**

Random Forest permite identificar qué features son más importantes para la predicción:

```python
feature_importance = rf_model.feature_importances_
```

Esto ayuda a entender qué variables influyen más en el salario.

---

### Modelo 2: Red Neuronal (Keras)

**¿Qué es una Red Neuronal?**

Una red neuronal es un modelo inspirado en el cerebro humano, compuesto por capas de neuronas artificiales interconectadas.

**Arquitectura utilizada**:

```python
Sequential([
    Input(shape=(24,)),        # Capa de entrada: 24 features
    Dense(128, activation='relu'),  # Capa oculta 1: 128 neuronas
    Dropout(0.3),              # Dropout: desactiva 30% de neuronas
    Dense(64, activation='relu'),   # Capa oculta 2: 64 neuronas
    Dropout(0.2),              # Dropout: desactiva 20% de neuronas
    Dense(32, activation='relu'),   # Capa oculta 3: 32 neuronas
    Dense(16, activation='relu'),   # Capa oculta 4: 16 neuronas
    Dense(1)                   # Capa de salida: 1 neurona (salario)
])
```

**Componentes explicados**:

1. **Input Layer (Capa de Entrada)**:
   - Recibe las 24 features normalizadas
   - No realiza cálculos, solo recibe datos

2. **Dense Layer (Capa Densa)**:
   - Cada neurona está conectada con todas las neuronas de la capa anterior
   - Fórmula: `output = activation(dot(input, weights) + bias)`
   - `Dense(128)` significa 128 neuronas en esa capa

3. **Activation Function (Función de Activación)**:
   - **ReLU (Rectified Linear Unit)**: `f(x) = max(0, x)`
   - Introduce no linealidad al modelo
   - Permite aprender patrones complejos
   - Si el valor es negativo → 0, si es positivo → mantiene el valor

4. **Dropout Layer (Regularización)**:
   - Durante el entrenamiento, desactiva aleatoriamente un porcentaje de neuronas
   - `Dropout(0.3)` desactiva 30% de las neuronas
   - **Propósito**: Prevenir overfitting
   - Solo actúa durante entrenamiento, no durante predicción

5. **Output Layer (Capa de Salida)**:
   - `Dense(1)`: Una sola neurona sin activación
   - Retorna un valor numérico continuo (el salario predicho)

**Configuración del entrenamiento**:

```python
model.compile(
    optimizer='adam',    # Algoritmo de optimización
    loss='mse',          # Mean Squared Error (error al cuadrado)
    metrics=['mae']      # Mean Absolute Error (error absoluto)
)
```

**Conceptos de compilación**:

- **Optimizer (Adam)**:
  - Algoritmo que ajusta los pesos de la red
  - Adam = Adaptive Moment Estimation
  - Ajusta automáticamente la tasa de aprendizaje

- **Loss Function (MSE)**:
  - Función que mide qué tan mal está la predicción
  - MSE = (predicción - real)²
  - Penaliza más los errores grandes

- **Metrics (MAE)**:
  - Métrica adicional para monitorear
  - MAE = |predicción - real|
  - Más interpretable que MSE

**Early Stopping**:

```python
EarlyStopping(
    monitor='val_loss',          # Monitorea el loss de validación
    patience=10,                 # Espera 10 epochs sin mejora
    restore_best_weights=True    # Restaura los mejores pesos
)
```

**Concepto**: Detiene el entrenamiento automáticamente cuando el modelo deja de mejorar, evitando overfitting.

**Hiperparámetros de entrenamiento**:

```python
model.fit(
    X_train_scaled, y_train,
    epochs=10,              # Máximo 10 iteraciones completas
    batch_size=32,          # Procesa 32 ejemplos a la vez
    validation_split=0.2,   # 20% de datos para validación
    callbacks=[early_stop]  # Aplica early stopping
)
```

**Conceptos**:
- **Epoch**: Una pasada completa por todos los datos de entrenamiento
- **Batch**: Subconjunto de datos procesado antes de actualizar pesos
- **Validation Split**: Separa datos para evaluar durante entrenamiento

---

## 📊 Métricas de Evaluación

### 1. MAE (Mean Absolute Error)

**Fórmula**:
```
MAE = (1/n) * Σ|y_predicho - y_real|
```

**Interpretación**:
- Promedio de las diferencias absolutas entre predicciones y valores reales
- **Unidades**: Dólares (en este caso)
- **Ejemplo**: MAE = $5,000 significa que en promedio, las predicciones se equivocan por $5,000

**Ventajas**:
- ✅ Fácil de interpretar
- ✅ En las mismas unidades que la variable objetivo
- ✅ No penaliza desproporcionadamente los errores grandes

### 2. RMSE (Root Mean Squared Error)

**Fórmula**:
```
RMSE = √[(1/n) * Σ(y_predicho - y_real)²]
```

**Interpretación**:
- Raíz cuadrada del promedio de errores al cuadrado
- **Unidades**: Dólares
- **Penaliza más los errores grandes** que MAE

**Ejemplo**:
- Error de $1,000: Contribuye 1,000,000 al cálculo
- Error de $10,000: Contribuye 100,000,000 al cálculo (100x más)

**Cuándo usar**:
- Cuando los errores grandes son especialmente problemáticos
- Cuando se quiere una métrica más estricta

### 3. R² (Coeficiente de Determinación)

**Fórmula**:
```
R² = 1 - (SS_res / SS_tot)

Donde:
SS_res = Σ(y_real - y_predicho)²  # Suma de residuos al cuadrado
SS_tot = Σ(y_real - y_media)²     # Varianza total
```

**Interpretación**:
- Mide qué porcentaje de la varianza de los datos es explicado por el modelo
- **Rango**: -∞ a 1 (generalmente entre 0 y 1)

**Valores**:
- **R² = 1.0**: Predicción perfecta
- **R² = 0.8**: El modelo explica 80% de la varianza
- **R² = 0.5**: El modelo explica 50% de la varianza
- **R² = 0.0**: El modelo no es mejor que predecir la media
- **R² < 0.0**: El modelo es peor que predecir la media

**Ejemplo práctico**:
```python
# Si R² = 0.75
# Significa que el modelo explica 75% de las variaciones en los salarios
# El 25% restante se debe a factores no capturados por el modelo
```

**Ventajas**:
- ✅ Independiente de la escala
- ✅ Fácil de interpretar como porcentaje

**Desventajas**:
- ❌ Puede ser engañoso con pocos datos
- ❌ No indica si el modelo tiene sesgo

### Comparación de Métricas

| Métrica | Unidades | Sensible a outliers | Interpretación |
|---------|----------|---------------------|----------------|
| MAE | Dólares | No | Error promedio absoluto |
| RMSE | Dólares | Sí | Error promedio (penaliza grandes errores) |
| R² | Sin unidad (0-1) | No | % de varianza explicada |

**¿Cuál usar?**
- **MAE**: Cuando todos los errores son igualmente importantes
- **RMSE**: Cuando los errores grandes son críticos
- **R²**: Para comparar modelos entre sí

---

## 📈 Resultados y Conclusiones

### Rendimiento de los Modelos

**Resultados típicos** (varían según ejecución):

**Random Forest**:
- MAE Test: ~$8,000 - $12,000
- R² Test: ~0.65 - 0.75
- Ventaja: Más estable, mejor feature importance

**Red Neuronal**:
- MAE Test: ~$10,000 - $15,000
- R² Test: ~0.60 - 0.70
- Ventaja: Puede capturar relaciones más complejas

### Insights Clave

1. **Features más importantes**:
   - Estado/ubicación geográfica
   - Nivel de experiencia (job_level)
   - Skills específicas (ej: liderazgo, nursing)

2. **Variabilidad salarial**:
   - Estados con mejores salarios: CA, NY, WA
   - Tipo Remote tiende a pagar más en promedio
   - Mid Senior > Associate en salario

3. **Skills más valiosas**:
   - Habilidades de liderazgo y gestión
   - Skills técnicas especializadas
   - Comunicación siempre presente pero no la mejor pagada

### Limitaciones del Modelo

1. **Datos incompletos**:
   - Solo ~5-10% de trabajos tienen salario extraíble
   - Puede haber sesgo de selección

2. **Extracción de salarios**:
   - Depende de que estén en el texto
   - Formatos no estándar pueden perderse

3. **Generalización**:
   - El modelo es específico para el mercado USA 2024
   - No considera factores externos (economía, inflación)

4. **Correlación vs Causalidad**:
   - El modelo encuentra correlaciones, no causas
   - Ejemplo: "Tener Python en el perfil" no causa el salario, pero está correlacionado

### Posibles Mejoras

1. **Más datos**:
   - Buscar fuentes adicionales de salarios
   - Web scraping de sitios especializados (Glassdoor, Indeed)

2. **Feature engineering avanzado**:
   - Análisis de sentimiento en descripciones
   - Embeddings de texto (Word2Vec, BERT)
   - Interacciones entre features

3. **Modelos más complejos**:
   - XGBoost, LightGBM
   - Redes neuronales profundas
   - Ensemble de múltiples modelos

4. **Validación temporal**:
   - Dividir datos por fecha (entrenar con 2023, probar con 2024)
   - Detectar tendencias temporales

---

## 🔑 Conceptos Adicionales

### Label Encoding

**Definición**: Convierte categorías en números enteros.

**Ejemplo**:
```python
le = LabelEncoder()
job_types = ['Remote', 'Onsite', 'Hybrid', 'Remote', 'Onsite']
encoded = le.fit_transform(job_types)
# Resultado: [2, 1, 0, 2, 1]
```

**Ventajas**: Simple, ahorra memoria
**Desventajas**: Implica orden (Remote=2 > Onsite=1)

### One-Hot Encoding

**Definición**: Crea una columna binaria por cada categoría.

**Ejemplo**:
```python
job_type: ['Remote', 'Onsite', 'Hybrid']

Se convierte en:
is_remote: [1, 0, 0]
is_onsite: [0, 1, 0]
is_hybrid: [0, 0, 1]
```

**Ventajas**: No implica orden
**Desventajas**: Crea muchas columnas si hay muchas categorías

### Train/Test Split

**Propósito**: Evaluar el modelo con datos que nunca vio durante entrenamiento.

**Concepto**:
- **Training set (80%)**: Datos para entrenar el modelo
- **Test set (20%)**: Datos para evaluar el rendimiento final

**Por qué es importante**:
- Previene sobreajuste (overfitting)
- Mide la capacidad de generalización
- Simula el rendimiento en producción

### Normalización vs Estandarización

**StandardScaler (usado en el proyecto)**:
```
x_scaled = (x - mean) / std
```
- Resultado: Media = 0, Desviación estándar = 1
- Mantiene la forma de la distribución
- Mejor para redes neuronales

**MinMaxScaler (alternativa)**:
```
x_scaled = (x - min) / (max - min)
```
- Resultado: Valores entre 0 y 1
- Sensible a outliers

### Callbacks en Keras

**Definición**: Funciones que se ejecutan en puntos específicos del entrenamiento.

**Early Stopping**:
- Monitorea una métrica (ej: val_loss)
- Detiene si no mejora en N epochs
- Restaura los mejores pesos

**Otros callbacks útiles**:
- **ModelCheckpoint**: Guarda el mejor modelo
- **ReduceLROnPlateau**: Reduce learning rate si no mejora
- **TensorBoard**: Visualización en tiempo real

---

## 📚 Librerías Utilizadas

### pandas
- **Propósito**: Manipulación de datos tabulares
- **Uso**: Cargar CSVs, merge, filtrado, groupby

### numpy
- **Propósito**: Operaciones numéricas y arrays
- **Uso**: Reshape, operaciones matemáticas

### matplotlib
- **Propósito**: Visualización de datos
- **Uso**: Gráficos de barras, histogramas, scatter plots

### scikit-learn
- **Propósito**: Machine Learning clásico
- **Componentes usados**:
  - `train_test_split`: División de datos
  - `LabelEncoder`: Codificación de categorías
  - `StandardScaler`: Normalización
  - `RandomForestRegressor`: Modelo de ensemble
  - Métricas: `mean_squared_error`, `mean_absolute_error`, `r2_score`

### tensorflow/keras
- **Propósito**: Deep Learning
- **Componentes usados**:
  - `Sequential`: Modelo secuencial
  - `Dense`: Capas densas
  - `Dropout`: Regularización
  - `EarlyStopping`: Callback de parada temprana

### re (regex)
- **Propósito**: Expresiones regulares
- **Uso**: Extracción de salarios de texto

---

## 💡 Ejercicios Propuestos

### Ejercicio 1: Experimentación con Hiperparámetros

Modifica los siguientes parámetros y observa cómo cambia el rendimiento:

1. **Random Forest**:
   - Aumenta `n_estimators` a 200
   - Cambia `max_depth` a 20
   - Observa cambios en R²

2. **Red Neuronal**:
   - Aumenta capas a 5 o 6
   - Cambia neuronas: [256, 128, 64, 32, 16]
   - Ajusta Dropout a 0.4

### Ejercicio 2: Feature Engineering

Crea nuevas features:

1. **Longitud del título del trabajo**:
   ```python
   df['title_length'] = df['job_title'].str.len()
   ```

2. **¿Es ciudad grande?**:
   ```python
   big_cities = ['New York', 'Los Angeles', 'Chicago', 'Houston']
   df['is_big_city'] = df['job_location'].apply(lambda x: 1 if any(city in str(x) for city in big_cities) else 0)
   ```

### Ejercicio 3: Análisis de Errores

Identifica dónde el modelo falla más:

```python
# Calcular errores
df_test['error'] = abs(y_test - y_pred_test)

# Top 10 peores predicciones
worst_predictions = df_test.nlargest(10, 'error')

# Analizar patrones comunes
```

### Ejercicio 4: Modelo Ensemble

Combina ambos modelos:

```python
# Predicción promedio de ambos modelos
y_pred_ensemble = (y_pred_rf + y_pred_nn) / 2

# Calcular métricas
mae_ensemble = mean_absolute_error(y_test, y_pred_ensemble)
r2_ensemble = r2_score(y_test, y_pred_ensemble)
```

---

## 🎓 Glosario de Términos

- **API**: Application Programming Interface
- **Batch**: Conjunto de ejemplos procesados simultáneamente
- **Bias**: Sesgo o término independiente en ecuaciones
- **CSV**: Comma-Separated Values (archivo de texto con datos tabulares)
- **DataFrame**: Estructura de datos tabular de pandas
- **Epoch**: Una pasada completa por todos los datos de entrenamiento
- **Feature**: Variable o característica de entrada del modelo
- **Label**: Etiqueta o variable objetivo a predecir
- **Loss**: Función de pérdida que mide el error del modelo
- **Overfitting**: Sobreajuste, cuando el modelo memoriza en lugar de aprender
- **Regex**: Expresiones regulares para búsqueda de patrones en texto
- **Scaler**: Transformador que normaliza o estandariza datos
- **Underfitting**: Subajuste, cuando el modelo es demasiado simple
- **Weights**: Pesos de las conexiones neuronales

---

## 📖 Referencias y Recursos

### Documentación Oficial

- **pandas**: https://pandas.pydata.org/docs/
- **scikit-learn**: https://scikit-learn.org/stable/
- **Keras**: https://keras.io/
- **TensorFlow**: https://www.tensorflow.org/

### Tutoriales Recomendados

- **Machine Learning con scikit-learn**: https://scikit-learn.org/stable/tutorial/
- **Deep Learning con Keras**: https://keras.io/guides/
- **Feature Engineering**: https://www.kaggle.com/learn/feature-engineering

### Cursos Online

- Coursera: Machine Learning by Andrew Ng
- Fast.ai: Practical Deep Learning
- Kaggle Learn: Machine Learning & Data Visualization

---

## 🔄 Workflow Completo

```
┌─────────────────────────────────────────────────────────────┐
│                    PROYECTO COMPLETO                         │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
        ┌───────────────────────────────────┐
        │   1. CARGA DE DATOS               │
        │   - 3 CSVs (jobs, skills, summary)│
        │   - Merge por job_link            │
        └───────────────┬───────────────────┘
                        │
                        ▼
        ┌───────────────────────────────────┐
        │   2. EXTRACCIÓN DE SALARIOS       │
        │   - Regex para encontrar rangos   │
        │   - Calcular promedios            │
        └───────────────┬───────────────────┘
                        │
                        ▼
        ┌───────────────────────────────────┐
        │   3. EDA (Análisis Exploratorio)  │
        │   - Distribuciones                │
        │   - Top skills y estados          │
        │   - Visualizaciones               │
        └───────────────┬───────────────────┘
                        │
                        ▼
        ┌───────────────────────────────────┐
        │   4. FEATURE ENGINEERING          │
        │   - Label encoding                │
        │   - One-hot encoding              │
        │   - Conteo de skills              │
        └───────────────┬───────────────────┘
                        │
                        ▼
        ┌───────────────────────────────────┐
        │   5. PREPARACIÓN                  │
        │   - Train/Test split (80/20)      │
        │   - Normalización (StandardScaler)│
        └───────────────┬───────────────────┘
                        │
            ┌───────────┴───────────┐
            │                       │
            ▼                       ▼
┌───────────────────┐   ┌───────────────────┐
│ 6A. RANDOM FOREST │   │ 6B. RED NEURONAL  │
│ - 100 árboles     │   │ - 5 capas densas  │
│ - max_depth=15    │   │ - Dropout         │
└────────┬──────────┘   └────────┬──────────┘
         │                       │
         └───────────┬───────────┘
                     │
                     ▼
        ┌───────────────────────────────────┐
        │   7. EVALUACIÓN                   │
        │   - MAE, RMSE, R²                 │
        │   - Visualización predicciones    │
        │   - Feature importance            │
        └───────────────┬───────────────────┘
                        │
                        ▼
        ┌───────────────────────────────────┐
        │   8. PREDICCIÓN PERSONALIZADA     │
        │   - Función predict_salary()      │
        │   - Ejemplos prácticos            │
        └───────────────────────────────────┘
```

---

## ✅ Checklist de Comprensión

Usa este checklist para verificar que entiendes todos los conceptos:

### Conceptos Básicos
- [ ] Entiendo qué es regresión vs clasificación
- [ ] Sé qué es un DataFrame de pandas
- [ ] Entiendo cómo funcionan las expresiones regulares
- [ ] Comprendo la diferencia entre train y test

### Feature Engineering
- [ ] Sé qué es Label Encoding
- [ ] Entiendo One-Hot Encoding
- [ ] Comprendo por qué normalizar datos
- [ ] Puedo explicar qué es un feature

### Random Forest
- [ ] Entiendo qué es un árbol de decisión
- [ ] Comprendo cómo funciona el ensemble
- [ ] Sé interpretar feature importance
- [ ] Conozco las ventajas y desventajas

### Red Neuronal
- [ ] Entiendo qué es una capa densa
- [ ] Comprendo la función de activación ReLU
- [ ] Sé para qué sirve Dropout
- [ ] Entiendo qué hace el optimizer
- [ ] Comprendo loss function y metrics

### Evaluación
- [ ] Puedo interpretar MAE
- [ ] Entiendo qué significa RMSE
- [ ] Sé interpretar R² score
- [ ] Comprendo cuándo usar cada métrica

### Avanzado
- [ ] Entiendo overfitting y cómo prevenirlo
- [ ] Comprendo el propósito de Early Stopping
- [ ] Sé qué son los hiperparámetros
- [ ] Puedo explicar el flujo completo del proyecto

---

## 📞 Contacto y Contribuciones

Este documento fue creado como guía educativa para entender el análisis predictivo de salarios en LinkedIn.

**Autor**: [Tu nombre]
**Fecha**: 2025
**Versión**: 1.0

Para preguntas o mejoras, contacta o abre un issue en el repositorio.

---

## 📝 Notas Finales

Este proyecto demuestra un pipeline completo de Machine Learning:

1. ✅ **Adquisición de datos**: CSVs de LinkedIn
2. ✅ **Limpieza y preprocesamiento**: Regex, manejo de nulos
3. ✅ **EDA**: Visualizaciones y análisis estadístico
4. ✅ **Feature Engineering**: Codificación y creación de variables
5. ✅ **Modelado**: Random Forest + Deep Learning
6. ✅ **Evaluación**: Múltiples métricas
7. ✅ **Interpretación**: Feature importance y análisis de resultados
8. ✅ **Predicción**: Función lista para usar en producción

**Habilidades adquiridas**:
- Manipulación de datos con pandas
- Expresiones regulares
- Feature engineering
- Random Forest y redes neuronales
- Evaluación de modelos de regresión
- Visualización de datos con matplotlib
- Deploy de funciones predictivas

---

*¡Felicitaciones por completar este proyecto! Ahora tienes las bases para construir sistemas predictivos más complejos.*
