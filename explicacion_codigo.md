# Explicación del Código — All-Star Predictor

## Índice
1. [preparar_datos.py](#1-preparar_datospy)
2. [entrenar_modelos.py](#2-entrenar_modelospy)

---

## 1. `preparar_datos.py`

### Importación

```python
import pandas as pd
```
Carga la librería **pandas**, la herramienta principal para manipular tablas de datos en Python. Se usa con el alias `pd` por convención — es más corto de escribir.

---

### Cargar los CSVs

```python
batting = pd.read_csv("Batting.csv")
allstar = pd.read_csv("AllstarFull.csv")
```
`pd.read_csv()` lee un archivo CSV y lo convierte en un **DataFrame** — una tabla con filas y columnas, como Excel pero en Python. El resultado se guarda en las variables `batting` y `allstar`. Los archivos originales no se tocan, solo se leen a memoria.

---

### Definir las columnas a sumar

```python
cols_stats = ['G','AB','R','H','2B','3B','HR','RBI','SB','CS',
              'BB','SO','IBB','HBP','SH','SF','GIDP']
```
Es solo una lista de strings con los nombres de las columnas numéricas de bateo. Se define por separado para no repetir la lista en el siguiente paso. No hace nada por sí sola, es solo una variable auxiliar.

---

### Agregar stints

```python
batting_agg = batting.groupby(['playerID','yearID'], as_index=False)[cols_stats].sum()
```
Esta es la línea más importante de la limpieza. Desglosada parte por parte:

- **`.groupby(['playerID','yearID'])`** — agrupa todas las filas que comparten el mismo `playerID` y `yearID`. Por ejemplo, todas las filas de Mike Trout en 2015 quedan en un mismo grupo.
- **`[cols_stats]`** — de ese grupo, toma solo las columnas de stats (no `teamID` ni `lgID` porque no son sumables con sentido).
- **`.sum()`** — suma todas las filas del grupo. Si un jugador jugó 80 partidos con un equipo y 40 con otro, queda una fila con 120 juegos.
- **`as_index=False`** — hace que `playerID` y `yearID` queden como columnas normales en el resultado, no como índice.

Resultado: una fila por jugador-año con sus stats totales de esa temporada.

---

### Filtros

```python
batting_f = batting_agg[
    (batting_agg['yearID'] >= 1969) & (batting_agg['AB'] >= 100)
].copy()
```

- **`batting_agg['yearID'] >= 1969`** — condición booleana: True/False por cada fila. True si el año es 1969 o posterior.
- **`batting_agg['AB'] >= 100`** — True si el jugador tuvo 100 o más at-bats ese año.
- **`&`** — operador "Y" lógico: la fila solo pasa si **ambas** condiciones son True.
- **`batting_agg[...]`** — filtra el DataFrame, quedándose solo con las filas donde la condición es True.
- **`.copy()`** — hace una copia independiente del resultado. Sin esto, pandas guarda solo una "vista" del original, lo que puede causar advertencias al modificar el DataFrame más adelante.

**Por qué estos filtros:**
- `yearID >= 1969`: béisbol moderno con juego divisional, post-integración y reglas estables.
- `AB >= 100`: elimina pitchers (que apenas baten) y jugadores de banca sin muestra representativa, sin necesitar otra tabla.

---

### Preparar el target

```python
allstars = allstar[['playerID','yearID']].drop_duplicates()
```
- **`allstar[['playerID','yearID']]`** — selecciona solo esas dos columnas, descartando todo lo demás (gameID, GP, startingPos) que no se necesita.
- **`.drop_duplicates()`** — elimina filas repetidas. En 1959-1962 hubo 2 juegos por año, por lo que un mismo jugador podría aparecer dos veces. Esto garantiza máximo una fila por jugador-año.

```python
allstars = allstars[allstars['yearID'] >= 1969].copy()
```
Mismo filtro de año que en Batting — solo se usan All-Stars del período moderno.

```python
allstars['is_allstar'] = 1
```
Agrega una columna nueva llamada `is_allstar` con valor `1` en todas las filas. Todos los que están en esta tabla fueron All-Stars, entonces todos valen 1. Esta es la etiqueta que se transferirá al dataset final vía el join.

---

### Left join

```python
df = batting_f.merge(allstars, on=['playerID','yearID'], how='left')
```
- **`.merge()`** — equivalente a un JOIN de SQL. Une dos DataFrames comparando columnas en común.
- **`on=['playerID','yearID']`** — la llave del join: busca filas donde coincidan tanto el jugador como el año.
- **`how='left'`** — left join: **todas** las filas de `batting_f` quedan en el resultado. Si tienen pareja en `allstars`, se añade `is_allstar=1`. Si no tienen pareja, la columna queda como `NaN`.

**Por qué left join y no inner join:** un inner join mantendría solo los jugadores que fueron All-Star, eliminando todos los ejemplos negativos (clase 0). El modelo necesita ver tanto All-Stars como no All-Stars para aprender a distinguirlos.

```python
df['is_allstar'] = df['is_allstar'].fillna(0).astype(int)
```
- **`.fillna(0)`** — reemplaza todos los `NaN` (jugadores sin pareja en AllstarFull) con `0`.
- **`.astype(int)`** — convierte la columna a entero. Sin esto quedaría como float (0.0 y 1.0) porque `NaN` es un tipo float en pandas.

---

### Feature engineering

```python
singles = df['H'] - df['2B'] - df['3B'] - df['HR']
```
Calcula los sencillos. No existe columna `1B` en el dataset — los sencillos son todos los hits que no son doble, triple ni jonrón. Las operaciones sobre columnas de pandas se aplican fila por fila automáticamente.

```python
df['AVG'] = df['H'] / df['AB']
```
Promedio de bateo. Divide hits entre at-bats para cada fila. El resultado se guarda como columna nueva en el mismo DataFrame.

```python
df['OBP'] = (df['H'] + df['BB'] + df['HBP']) / (df['AB'] + df['BB'] + df['HBP'] + df['SF'])
```
On-base percentage. Numerador: todas las formas de llegar a base (hits + walks + golpeado por lanzamiento). Denominador: todas las oportunidades (at-bats + walks + golpeado + elevados de sacrificio). Más completo que el AVG porque incluye walks.

```python
df['SLG'] = (singles + 2*df['2B'] + 3*df['3B'] + 4*df['HR']) / df['AB']
```
Slugging. Cada tipo de hit vale sus bases: sencillo=1, doble=2, triple=3, jonrón=4. Se divide entre AB para normalizar. Mide poder.

```python
df['OPS']     = df['OBP'] + df['SLG']
df['ISO']     = df['SLG'] - df['AVG']
df['BB_rate'] = df['BB'] / (df['AB'] + df['BB'])
df['K_rate']  = df['SO'] / df['AB']
```
- **OPS** — suma OBP y SLG. La métrica ofensiva más usada en béisbol moderno.
- **ISO** — restar AVG a SLG elimina los sencillos, dejando solo el poder extra-base.
- **BB_rate** — walks dividido entre todas las apariciones al plato. Mide disciplina.
- **K_rate** — ponches dividido entre at-bats. Mide tendencia a poncharse.

---

### Verificación

```python
print(f"Shape: {df.shape}")
```
`.shape` es un atributo de cualquier DataFrame que devuelve una tupla `(filas, columnas)`. Imprime `(22402, 27)`.

```python
nulls = df.isnull().sum()
print(nulls[nulls > 0] if nulls.sum() > 0 else "  Ninguno")
```
- **`.isnull()`** — devuelve un DataFrame de True/False indicando dónde hay valores nulos.
- **`.sum()`** — suma los True (que valen 1) por columna — da el conteo de nulos por columna.
- **`nulls[nulls > 0]`** — filtra para mostrar solo las columnas que sí tienen nulos. Si no hay ninguno, imprime "Ninguno".

```python
train = df[df['yearID'] <= 2010]
val   = df[(df['yearID'] > 2010) & (df['yearID'] <= 2018)]
test  = df[df['yearID'] > 2018]
```
Solo para imprimir los conteos del split y verificar que los números cuadran. No se guardan en archivo.

---

### Exportar

```python
df.to_csv('dataset_final.csv', index=False)
```
- **`.to_csv()`** — escribe el DataFrame a un archivo CSV.
- **`index=False`** — por defecto pandas incluiría una columna extra con el número de fila (0, 1, 2...). Con `index=False` se omite esa columna innecesaria.

---
---

## 2. `entrenar_modelos.py`

### Importaciones

```python
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
```
- **`pandas`** — igual que antes, para manejar el DataFrame.
- **`sklearn`** (scikit-learn) — la librería estándar de machine learning en Python. Se importan módulos específicos:
  - `LogisticRegression` — el modelo de regresión logística
  - `RandomForestClassifier` — el modelo de random forest para clasificación
  - `StandardScaler` — herramienta de escalado de features
  - `classification_report`, `confusion_matrix`, `roc_auc_score` — funciones para calcular métricas

---

### Cargar y partir el dataset

```python
df = pd.read_csv('dataset_final.csv')
```
Lee el archivo que generó `preparar_datos.py`. Ya viene limpio, con features derivadas y la columna `is_allstar`.

```python
train = df[df['yearID'] <= 2010]
val   = df[(df['yearID'] > 2010) & (df['yearID'] <= 2018)]
test  = df[df['yearID'] > 2018]
```
Divide el DataFrame en tres subconjuntos filtrando por año. Los rangos no se solapan — cada fila cae en exactamente uno de los tres.

- **Train (1969-2010):** el modelo aprende de estos datos.
- **Validación (2011-2018):** compara modelos sin que hayan visto estos datos durante el entrenamiento.
- **Test (2019-2025):** se toca **una sola vez**, al final. Usarlo antes sesgaría la evaluación.

```python
FEATURES = ['G','AB','R','H','2B','3B','HR','RBI','SB','CS','BB','SO',
            'IBB','HBP','SH','SF','GIDP','AVG','OBP','SLG','OPS','ISO','BB_rate','K_rate']
```
Lista de las 24 columnas que serán las variables de entrada del modelo. En mayúsculas por convención de Python — indica que es una constante que no cambia. Se excluyen `playerID` (no es estadística de bateo) y `yearID` (ya se usó para el split).

```python
X_train, y_train = train[FEATURES], train['is_allstar']
X_val,   y_val   = val[FEATURES],   val['is_allstar']
X_test,  y_test  = test[FEATURES],  test['is_allstar']
```
Separa cada conjunto en **X** (features, lo que el modelo recibe como entrada) e **y** (target, lo que debe predecir). Python permite asignar dos variables a la vez con una coma. Por convención en ML: X en mayúscula (es una matriz), y en minúscula (es un vector).

---

### Escalado

```python
scaler = StandardScaler()
```
Crea un objeto `StandardScaler`. Todavía no hace nada — es como crear una calculadora vacía. Internamente guardará la media y desviación estándar de cada feature cuando se entrene.

```python
X_train_s = scaler.fit_transform(X_train)
```
- **`.fit()`** — calcula y guarda la media y desviación estándar de cada columna **usando solo los datos de train**.
- **`.transform()`** — aplica la transformación: a cada valor le resta la media y divide entre la desviación estándar. El resultado es que cada feature queda con media ≈ 0 y desviación ≈ 1.
- **`.fit_transform()`** — hace ambas cosas en un solo paso.

**Por qué escalar:** la Regresión Logística es sensible a la magnitud de los valores. Una feature que va de 0 a 600 (AB) dominaría sobre una que va de 0 a 1 (AVG) si no se normalizan.

```python
X_val_s  = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)
```
Solo `.transform()`, **nunca** `.fit_transform()` en val o test. El scaler ya aprendió la escala de train — se aplica esa misma escala a los demás conjuntos. Si se volviera a hacer `.fit()` con val o test, se estaría usando información futura para escalar — eso es **data leakage** y inflaría artificialmente las métricas.

---

### Regresión Logística

```python
lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
```
Crea el modelo con estos parámetros:

- **`class_weight='balanced'`** — calcula automáticamente el peso de cada clase proporcional a su frecuencia inversa. Como hay ~9x más clase 0 que clase 1, los errores en clase 1 pesan ~9x más durante el entrenamiento. Esto fuerza al modelo a no ignorar a los All-Stars.
- **`max_iter=1000`** — número máximo de iteraciones del optimizador interno. El valor por defecto (100) a veces no es suficiente para converger con muchas features. 1000 es seguro.
- **`random_state=42`** — semilla aleatoria. Garantiza que si se corre el script dos veces se obtienen exactamente los mismos resultados. El número 42 no tiene significado especial, es convención en la comunidad ML.

```python
lr.fit(X_train_s, y_train)
```
**Entrena el modelo.** Internamente, la regresión logística busca un conjunto de pesos (uno por feature) que minimice los errores de clasificación en train. Al terminar, `lr` tiene guardados esos pesos y está listo para predecir.

---

### Random Forest

```python
rf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1)
```
- **`n_estimators=200`** — construye 200 árboles de decisión independientes. Más árboles = resultados más estables, pero más tiempo de entrenamiento. 200 es un buen balance.
- **`class_weight='balanced'`** — mismo efecto que en LR.
- **`random_state=42`** — reproducibilidad.
- **`n_jobs=-1`** — usa todos los núcleos disponibles del CPU para entrenar los 200 árboles en paralelo. Sin esto los entrenaría de uno en uno (mucho más lento).

```python
rf.fit(X_train_s, y_train)
```
Mismo concepto que `lr.fit()`. Internamente construye los 200 árboles, cada uno entrenado con una muestra aleatoria del dataset y un subconjunto aleatorio de features.

---

### Función `evaluar`

```python
def evaluar(nombre, modelo, X, y):
```
Define una función reutilizable para no repetir el código de evaluación tres veces (LR en val, RF en val, mejor en test). Recibe el nombre del modelo, el objeto modelo entrenado, las features X y el target real y.

```python
    y_pred = modelo.predict(X)
```
El modelo predice la clase (0 o 1) para cada fila de X. Usa el umbral de 0.5: si la probabilidad interna es ≥ 0.5 predice 1; si es < 0.5 predice 0. El resultado es un array de 0s y 1s.

```python
    y_prob = modelo.predict_proba(X)[:, 1]
```
- **`.predict_proba()`** — en vez de la clase, devuelve la **probabilidad** de cada clase. Para cada fila devuelve dos números: `[prob_clase_0, prob_clase_1]`. El resultado es una matriz de forma `(n_filas, 2)`.
- **`[:, 1]`** — selecciona la segunda columna (índice 1) de esa matriz: la probabilidad de ser All-Star. El `:` significa "todas las filas".

```python
    auc = roc_auc_score(y, y_prob)
```
Calcula el ROC-AUC comparando el target real (`y`) contra las probabilidades predichas (`y_prob`). Funciona mejor con probabilidades que con clases binarias porque mide la capacidad de separación a todos los umbrales posibles, no solo al umbral de 0.5.

```python
    f1_allstar = float(classification_report(y, y_pred, output_dict=True)['1']['f1-score'])
```
- **`classification_report(..., output_dict=True)`** — en vez de texto, devuelve un diccionario con todas las métricas por clase.
- **`['1']`** — accede a las métricas de la clase 1 (All-Star). La clave es el string `'1'`, no el número.
- **`['f1-score']`** — extrae el F1 de esa clase.
- **`float(...)`** — convierte a número Python estándar por si viene como tipo numpy.

```python
    cm = confusion_matrix(y, y_pred)
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"  FN={cm[1,0]}  TP={cm[1,1]}")
```
`confusion_matrix()` devuelve una matriz 2x2. Las posiciones son:

| | Predicho 0 | Predicho 1 |
|---|---|---|
| **Real 0** | `cm[0,0]` = TN | `cm[0,1]` = FP |
| **Real 1** | `cm[1,0]` = FN | `cm[1,1]` = TP |

- **TN** (True Negative) — predijo No All-Star y tenía razón
- **FP** (False Positive) — predijo All-Star pero no lo era
- **FN** (False Negative) — predijo No All-Star pero sí era All-Star
- **TP** (True Positive) — predijo All-Star y tenía razón

```python
    return f1_allstar, auc
```
Devuelve los dos valores más importantes para poder compararlos fuera de la función.

---

### Importancia de features

```python
importances = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
```
- **`rf.feature_importances_`** — atributo que Random Forest calcula automáticamente durante el entrenamiento. Es un array con un número por feature indicando cuánto contribuyó esa feature a reducir el error en los árboles. Los valores suman 1.0 en total.
- **`pd.Series(..., index=FEATURES)`** — convierte el array en una Serie de pandas, asociando cada valor con el nombre de su feature.
- **`.sort_values(ascending=False)`** — ordena de mayor a menor importancia.

```python
for feat, imp in importances.head(10).items():
    print(f"  {feat:<10} {imp:.4f}")
```
- **`.head(10)`** — toma solo los primeros 10.
- **`.items()`** — itera devolviendo pares `(nombre_feature, valor)`.
- **`{feat:<10}`** — imprime el nombre con ancho mínimo de 10 caracteres, alineado a la izquierda, para que los números queden alineados en columna.

---

### Selección del mejor modelo y evaluación en test

```python
mejor_nombre = "RANDOM FOREST" if (f1_rf + auc_rf) >= (f1_lr + auc_lr) else "REGRESIÓN LOGÍSTICA"
```
Expresión condicional en una línea (equivale a un if/else). Suma F1 + AUC de cada modelo y el que tenga mayor suma gana. En los resultados: LR obtuvo (0.56 + 0.921 = 1.481) vs RF (0.35 + 0.920 = 1.270), entonces ganó LR.

```python
mejor_modelo = rf if mejor_nombre == "RANDOM FOREST" else lr
```
Asigna el objeto modelo ganador a `mejor_modelo` para pasarlo a `evaluar()`.

```python
evaluar(mejor_nombre, mejor_modelo, X_test_s, y_test)
```
Llama a la función con los datos de **test** — el único momento en que el conjunto de test se usa. Se reportan las métricas finales reales del proyecto.

---

## Flujo completo del proyecto

```
Batting.csv ──┐
              ├──► preparar_datos.py ──► dataset_final.csv ──► entrenar_modelos.py ──► métricas
AllstarFull ──┘
```

| Script | Input | Output |
|---|---|---|
| `preparar_datos.py` | `Batting.csv`, `AllstarFull.csv` | `dataset_final.csv` |
| `entrenar_modelos.py` | `dataset_final.csv` | Métricas en consola |
