# Predictor de Jugadores All-Star — Documentación del Proyecto

## Índice
1. [Descripción general del proyecto](#1-descripción-general-del-proyecto)
2. [Dataset utilizado](#2-dataset-utilizado)
3. [Limpieza y preparación de datos](#3-limpieza-y-preparación-de-datos)
4. [Entrenamiento del modelo](#4-entrenamiento-del-modelo)
5. [Resultados obtenidos](#5-resultados-obtenidos)
6. [Guardado del modelo](#6-guardado-del-modelo)
7. [Cómo usar el modelo para predecir](#7-cómo-usar-el-modelo-para-predecir)

---

## 1. Descripción general del proyecto

**Objetivo:** Predecir si un jugador de béisbol de las Grandes Ligas (MLB) será seleccionado para el Juego de Estrellas (All-Star Game) en una temporada dada, usando únicamente sus estadísticas de bateo.

**Tipo de problema:** Clasificación binaria.
- Clase 1 → el jugador **fue** All-Star ese año
- Clase 0 → el jugador **no fue** All-Star ese año

**Fuente de datos:** Lahman Baseball Database — dataset histórico de estadísticas MLB desde 1871.

**Archivos del proyecto:**

| Archivo | Descripción |
|---|---|
| `Batting.csv` | Estadísticas de bateo por jugador-temporada-equipo (original, no modificado) |
| `AllstarFull.csv` | Registro de selecciones al All-Star Game (original, no modificado) |
| `dataset_final.csv` | Dataset limpio y listo para modelar (generado por el proyecto) |
| `preparar_datos.py` | Script de limpieza, joins y feature engineering |
| `entrenar_modelos.py` | Script de entrenamiento, evaluación, comparación y guardado del modelo |
| `predecir.py` | Script para predecir un jugador nuevo con el modelo guardado |
| `modelo.pkl` | Modelo entrenado serializado (generado por `entrenar_modelos.py`) |
| `scaler.pkl` | Scaler entrenado serializado (generado por `entrenar_modelos.py`) |

---

## 2. Dataset utilizado

### Batting.csv
- **128,598 filas** — cubre temporadas de 1871 a 2025
- **Una fila = un jugador + un año + un equipo**
- Si un jugador fue traspasado a media temporada, aparece con **varias filas ese año** (una por equipo), identificadas con la columna `stint` (1, 2, 3...)

Columnas principales:

| Columna | Significado |
|---|---|
| `playerID` | ID único del jugador (ej. `troutmi01`) |
| `yearID` | Año de la temporada |
| `stint` | Número de equipo en el año (1 = primer equipo, 2 = segundo, etc.) |
| `G` | Juegos jugados |
| `AB` | At-bats (turnos al bate oficiales) |
| `R` | Carreras anotadas |
| `H` | Hits totales |
| `2B` | Dobles |
| `3B` | Triples |
| `HR` | Jonrones |
| `RBI` | Carreras impulsadas |
| `SB` | Bases robadas |
| `CS` | Veces atrapado robando |
| `BB` | Bases por bolas (walks) |
| `SO` | Ponches (strikeouts) |
| `IBB` | Bases intencionales |
| `HBP` | Golpeado por lanzamiento |
| `SH` | Toque de sacrificio |
| `SF` | Elevado de sacrificio |
| `GIDP` | Doble play bateado |

### AllstarFull.csv
- **6,425 filas** — cubre el All-Star Game desde 1933 (primer año del juego)
- **Una fila = una aparición de un jugador en el All-Star Game**
- Entre 1959 y 1962 hubo **dos juegos por año**, por lo que un mismo jugador puede tener 2 o 3 filas en esos años

Columnas relevantes para el proyecto:

| Columna | Significado |
|---|---|
| `playerID` | ID del jugador (misma clave que en Batting) |
| `yearID` | Año del juego |
| `GP` | 1 si jugó, 0 si fue seleccionado pero no jugó (lesión u otra razón) |

> **Nota:** Para el target usamos únicamente `playerID` + `yearID`. No importa si jugó o no (GP), si fue seleccionado ese año se cuenta como All-Star.

---

## 3. Limpieza y preparación de datos

Todo este proceso está implementado en `preparar_datos.py`.

### Paso 1 — Agregar stints de Batting

**Problema:** un jugador traspasado aparece con varias filas en Batting el mismo año. Si hacemos el join directamente, ese jugador quedará con estadísticas duplicadas o incompletas.

**Solución:** agrupar por `(playerID, yearID)` y **sumar** todas sus estadísticas. Así, sin importar cuántos equipos tuvo, queda una sola fila con sus stats totales del año.

```python
cols_stats = ['G','AB','R','H','2B','3B','HR','RBI','SB','CS',
              'BB','SO','IBB','HBP','SH','SF','GIDP']
batting_agg = batting.groupby(['playerID','yearID'], as_index=False)[cols_stats].sum()
```

Se descartan `teamID` y `lgID` porque no son features de bateo y no son sumables de forma significativa.

### Paso 2 — Filtrar por año y mínimo de at-bats

**Filtro de año (`yearID >= 1969`):** Se usa 1969 como punto de corte porque es el primer año del béisbol verdaderamente moderno: juego divisional establecido, mound bajado a altura estándar, liga integrada y sin anomalías históricas. Usar datos anteriores introduciría ruido de eras con reglas y contexto muy distintos.

**Filtro de at-bats (`AB >= 100`):** Elimina dos tipos de filas problemáticas sin necesitar otra tabla:
1. **Pitchers** — en la Liga Nacional los pitchers a veces baten, pero con muy pocos AB (0-20 al año). Sus estadísticas de bateo son irrelevantes y confundirían al modelo.
2. **Jugadores de banca profunda** — jugadores con muy poca muestra cuyas stats no son representativas.

```python
batting_f = batting_agg[(batting_agg['yearID'] >= 1969) & (batting_agg['AB'] >= 100)].copy()
# Resultado: 22,402 filas
```

### Paso 3 — Preparar el target desde AllstarFull

**Problema:** AllstarFull tiene filas duplicadas por jugador-año en los años con dos juegos (1959-1962) y algunos casos atípicos. Si hacemos el join sin limpiar, esos jugadores quedarán con `is_allstar = 1` duplicado.

**Solución:** eliminar duplicados y quedarnos solo con las columnas que necesitamos.

```python
allstars = allstar[['playerID','yearID']].drop_duplicates()
allstars = allstars[allstars['yearID'] >= 1969]
allstars['is_allstar'] = 1
```

### Paso 4 — Left join para crear el target

Se hace un **left join** entre el Batting filtrado y los All-Stars. Esto garantiza que:
- Todos los bateadores con AB ≥ 100 quedan en el dataset
- Los que aparecen en AllstarFull reciben `is_allstar = 1`
- Los que **no** aparecen reciben `is_allstar = 0`

```python
df = batting_f.merge(allstars, on=['playerID','yearID'], how='left')
df['is_allstar'] = df['is_allstar'].fillna(0).astype(int)
```

**¿Por qué left join y no inner join?** Un inner join mantendría solo los jugadores que fueron All-Star, eliminando todos los ejemplos negativos (clase 0). El modelo necesita ver tanto All-Stars como no All-Stars para aprender a distinguirlos.

### Paso 5 — Feature engineering (estadísticas derivadas)

Las estadísticas crudas (H, HR, RBI...) son útiles, pero las **métricas derivadas de la sabermetría** son más informativas porque normalizan por oportunidad. Un jugador con 150 hits en 600 AB no es igual que uno con 150 hits en 450 AB.

| Feature | Fórmula | Qué mide |
|---|---|---|
| `AVG` | H / AB | Promedio de bateo — hits por turno |
| `OBP` | (H + BB + HBP) / (AB + BB + HBP + SF) | Tasa de llegar a base por cualquier medio |
| `SLG` | (1B + 2·2B + 3·3B + 4·HR) / AB | Poder: bases totales por turno |
| `OPS` | OBP + SLG | Métrica combinada más usada en béisbol moderno |
| `ISO` | SLG − AVG | Poder puro (excluye sencillos) |
| `BB_rate` | BB / (AB + BB) | Disciplina en el plato |
| `K_rate` | SO / AB | Tendencia a poncharse |

> Nota: `1B = H − 2B − 3B − HR`

### Resultado del pipeline de datos

| Métrica | Valor |
|---|---|
| Total de filas | 22,402 |
| All-Stars (clase 1) | 2,422 (10.8%) |
| No All-Stars (clase 0) | 19,980 (89.2%) |
| Valores nulos | 0 |
| Columnas totales | 27 |

---

## 4. Entrenamiento del modelo

Todo este proceso está implementado en `entrenar_modelos.py`.

### División train / validación / test

Se hace un **split temporal**, no aleatorio. La razón: en un problema real, siempre predices el futuro con información del pasado. Un split aleatorio mezclaría años, permitiendo que el modelo "vea" datos de 2020 durante el entrenamiento y prediga 2015 — lo cual no es una simulación realista.

| Conjunto | Años | Filas | All-Stars |
|---|---|---|---|
| **Train** | 1969 – 2010 | 15,964 | 1,782 |
| **Validación** | 2011 – 2018 | 3,477 | 361 |
| **Test** | 2019 – 2025 | 2,961 | 279 |

- **Train:** el modelo aprende de estos datos.
- **Validación:** se usa para comparar modelos y ajustar. El modelo no lo vio durante el entrenamiento.
- **Test:** se toca **una sola vez**, al final, para reportar el resultado real. Usarlo antes sesgaría la evaluación.

### Features utilizadas (25 columnas)

```
G, AB, R, H, 2B, 3B, HR, RBI, SB, CS, BB, SO, IBB, HBP, SH, SF, GIDP,
AVG, OBP, SLG, OPS, ISO, BB_rate, K_rate
```

Se excluyeron `playerID` (no es una estadística) y `yearID` (ya fue usado para el split).

### Escalado de features

La Regresión Logística es sensible a la magnitud de los valores — una feature que va de 0 a 600 (AB) dominaría sobre una que va de 0 a 1 (AVG) si no se normalizan. Por eso se aplica `StandardScaler`: transforma cada feature para que tenga media 0 y desviación estándar 1.

**Regla crítica:** el scaler se **ajusta solo con train** y luego se aplica igual a validación y test. Si lo ajustáramos con todo el dataset, el modelo "vería" información futura (data leakage), inflando artificialmente las métricas.

```python
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)   # aprende la escala aquí
X_val_s   = scaler.transform(X_val)         # aplica la misma escala
X_test_s  = scaler.transform(X_test)        # aplica la misma escala
```

### Desbalance de clases

Solo el 10.8% de las filas son All-Stars. Si el modelo aprende con datos tal cual, la solución más fácil es predecir siempre 0 — así acierta el 89% de las veces sin aprender nada útil.

**Solución:** `class_weight='balanced'` en ambos modelos. Este parámetro hace que los errores en la clase minoritaria (All-Stars) pesen más durante el entrenamiento, forzando al modelo a prestarles atención.

### Modelo 1 — Regresión Logística

La Regresión Logística calcula una **combinación lineal ponderada** de todas las features y la pasa por una función sigmoide para obtener una probabilidad entre 0 y 1. Si la probabilidad supera un umbral (por defecto 0.5), predice clase 1.

```python
lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
```

- `class_weight='balanced'`: compensa el desbalance
- `max_iter=1000`: iteraciones suficientes para que el optimizador converja
- `random_state=42`: reproducibilidad

### Modelo 2 — Random Forest

Un Random Forest construye **200 árboles de decisión** independientes, cada uno entrenado con una muestra aleatoria del dataset y un subconjunto aleatorio de features. La predicción final es la **votación mayoritaria** de todos los árboles. Esta aleatoriedad reduce el sobreajuste respecto a un solo árbol.

```python
rf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42)
```

- `n_estimators=200`: número de árboles — más árboles dan resultados más estables
- `class_weight='balanced'`: misma corrección de desbalance
- `random_state=42`: reproducibilidad

---

## 5. Resultados obtenidos

### Por qué no se usa accuracy como métrica principal

En un dataset con 89% de negativos, un modelo que prediga **siempre 0** obtiene 89% de accuracy sin aprender absolutamente nada. Por eso se usan métricas más informativas:

| Métrica | Qué mide |
|---|---|
| **Precision** | De los jugadores que predije como All-Star, ¿qué fracción sí lo era? |
| **Recall** | De todos los All-Stars reales, ¿qué fracción detecté? |
| **F1** | Media armónica de precision y recall — balance entre ambos |
| **ROC-AUC** | Qué tan bien separa el modelo las dos clases (0.5 = azar, 1.0 = perfecto) |

### Resultados en validación (2011-2018)

#### Regresión Logística

```
Matriz de confusión:
              Predicho 0    Predicho 1
Real 0  →       2,792          324      ← 324 no-All-Stars clasificados como All-Star
Real 1  →          96          265      ← 96 All-Stars reales que el modelo perdió
```

- **TN = 2,792** — no-All-Stars correctamente identificados
- **FP = 324** — falsos positivos (modelo dijo All-Star, no lo era)
- **FN = 96** — falsos negativos (All-Stars que el modelo no detectó)
- **TP = 265** — All-Stars correctamente identificados

| Métrica | Clase 0 (No All-Star) | Clase 1 (All-Star) |
|---|---|---|
| Precision | 0.97 | 0.45 |
| Recall | 0.90 | 0.73 |
| F1 | 0.93 | **0.56** |
| ROC-AUC | — | **0.921** |

Interpretación: el modelo detecta el 73% de los All-Stars reales. Cuando dice "All-Star", acierta el 45% de las veces. El ROC-AUC de 0.921 indica excelente capacidad de separación.

#### Random Forest

```
Matriz de confusión:
              Predicho 0    Predicho 1
Real 0  →       3,100           16
Real 1  →         282           79
```

| Métrica | Clase 0 (No All-Star) | Clase 1 (All-Star) |
|---|---|---|
| Precision | 0.92 | 0.83 |
| Recall | 0.99 | 0.22 |
| F1 | 0.95 | **0.35** |
| ROC-AUC | — | **0.920** |

Interpretación: el RF es muy conservador. Cuando dice "All-Star" casi siempre acierta (83%), pero solo detecta el 22% de los All-Stars reales — deja pasar al 78%.

### Comparación entre modelos

| | Regresión Logística | Random Forest |
|---|---|---|
| F1 All-Star (validación) | **0.56** ✓ | 0.35 |
| ROC-AUC (validación) | **0.921** ✓ | 0.920 |
| Recall — All-Stars detectados | **73%** | 22% |
| Precision — aciertos cuando dice All-Star | 45% | 83% |

**Ganadora: Regresión Logística.** Ambos modelos tienen el mismo ROC-AUC (capacidad de separación idéntica), pero la LR logra un mejor balance entre precision y recall, resultando en el doble de F1. El RF es demasiado conservador y se pierde la mayoría de los All-Stars.

### Top-10 features más importantes (Random Forest)

| Feature | Importancia | Interpretación |
|---|---|---|
| R (carreras) | 0.109 | Los mejores bateadores anotan más |
| H (hits) | 0.108 | Volumen de producción ofensiva |
| AB (at-bats) | 0.082 | Jugar más → más oportunidades → más All-Stars |
| RBI (impulsadas) | 0.074 | Producción con corredores en base |
| OPS | 0.061 | Métrica combinada más predictiva |
| BB (walks) | 0.047 | Disciplina → mejor OBP |
| G (juegos) | 0.046 | Estar sano toda la temporada |
| 2B (dobles) | 0.045 | Poder extra-base |
| SLG | 0.044 | Poder total |
| AVG | 0.043 | Promedio clásico |

### Resultado final en test (2019-2025) — Regresión Logística

```
Matriz de confusión:
              Predicho 0    Predicho 1
Real 0  →       2,534          148
Real 1  →         102          177
```

| Métrica | Valor |
|---|---|
| F1 All-Star | **0.59** |
| ROC-AUC | **0.911** |
| Recall | 63% (encontró 177 de 279 All-Stars) |
| Precision | 54% |

El F1 en test (0.59) es mayor que en validación (0.56), lo que confirma que el modelo **no está sobreajustado** y generaliza bien a temporadas que nunca vio.

**Interpretación global:** en 9 de cada 10 comparaciones entre un All-Star real y un jugador promedio, el modelo le asigna mayor probabilidad al All-Star. Los errores que comete son explicables: hay factores no capturables con estadísticas puras (popularidad del jugador, tamaño del mercado del equipo, posición en el campo).

---

## 6. Guardado del modelo

Al terminar el entrenamiento, `entrenar_modelos.py` guarda dos archivos en disco usando el módulo `pickle` de Python:

```python
with open('modelo.pkl', 'wb') as f:
    pickle.dump(mejor_modelo, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
```

| Archivo | Contenido | Para qué sirve |
|---|---|---|
| `modelo.pkl` | El modelo de Regresión Logística ya entrenado | Hacer predicciones sin reentrenar |
| `scaler.pkl` | El StandardScaler con la escala aprendida de train | Escalar las stats de jugadores nuevos igual que durante el entrenamiento |

**Por qué guardar ambos:** el modelo espera recibir los datos en la misma escala que usó durante el entrenamiento. Si solo guardas el modelo pero no el scaler, no puedes escalar correctamente los datos nuevos y las predicciones serán incorrectas.

**Formato `.pkl` (pickle):** es el formato estándar de Python para serializar objetos — convierte cualquier objeto de Python (el modelo, el scaler) en un archivo binario que se puede guardar y volver a cargar más tarde. El modelo solo necesita entrenarse una vez; los `.pkl` se cargan en segundos.

**Cuándo reentrenar:** si se actualizan los datos históricos (nueva temporada) o se cambian los hiperparámetros, hay que correr `entrenar_modelos.py` de nuevo para generar `modelo.pkl` y `scaler.pkl` actualizados.

---

## 7. Cómo usar el modelo para predecir

El flujo completo de predicción está implementado en `predecir.py`. Requiere que `modelo.pkl` y `scaler.pkl` existan (generados por `entrenar_modelos.py`).

### Flujo de una predicción

```
Stats crudas del jugador (G, AB, H, HR, RBI...)
        ↓
Calcular features derivadas (AVG, OBP, SLG, OPS...)
        ↓
Escalar con scaler.pkl (misma escala que el entrenamiento)
        ↓
modelo.pkl → probabilidad de ser All-Star
        ↓
Resultado: "78.3% de probabilidad — MUY PROBABLE All-Star"
```

### Cómo correrlo

**Paso 1 — Entrenar y guardar el modelo (solo la primera vez):**
```
python entrenar_modelos.py
```
Genera `modelo.pkl` y `scaler.pkl`.

**Paso 2 — Editar las stats del jugador en `predecir.py`:**
```python
jugador = {
    'nombre': 'Nombre del jugador',
    'G':    155,   # Juegos jugados
    'AB':   580,   # At-bats
    'R':     95,   # Carreras anotadas
    'H':    175,   # Hits
    '2B':    35,   # Dobles
    '3B':     4,   # Triples
    'HR':    30,   # Jonrones
    'RBI':  100,   # Carreras impulsadas
    'SB':    10,   # Bases robadas
    'CS':     3,   # Atrapado robando
    'BB':    70,   # Walks
    'SO':   120,   # Ponches
    'IBB':    8,   # Bases intencionales
    'HBP':    5,   # Golpeado por lanzamiento
    'SH':     1,   # Toque de sacrificio
    'SF':     6,   # Elevado de sacrificio
    'GIDP':  12,   # Doble play bateado
}
```

**Paso 3 — Correr la predicción:**
```
python predecir.py
```

### Ejemplo de output

```
=============================================
Jugador: Jugador de ejemplo
=============================================
Probabilidad de ser All-Star: 90.8%

Predicción: MUY PROBABLE All-Star — estadísticas de élite

Stats clave:
  AVG: 0.302  OBP: 0.378  SLG: 0.531  OPS: 0.909
```

### Cómo interpretar el resultado

| Probabilidad | Interpretación |
|---|---|
| > 70% | Muy probable All-Star — estadísticas claramente de élite |
| 50% – 70% | Probable All-Star — en zona de incertidumbre |
| 30% – 50% | Poco probable — buen jugador pero no de All-Star |
| < 30% | No All-Star — stats por debajo del nivel requerido |

> **Nota sobre el umbral:** el modelo predice "All-Star" cuando la probabilidad es ≥ 50% (umbral por defecto). Bajar el umbral detecta más All-Stars pero aumenta los falsos positivos; subirlo hace la predicción más conservadora y precisa. Para el frontend se recomienda mostrar siempre la probabilidad numérica, no solo la etiqueta sí/no.
