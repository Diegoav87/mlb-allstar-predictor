import pandas as pd
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score, precision_score, recall_score

df = pd.read_csv("dataset_final.csv")


# --- Split temporal ---
# Dividimos por año, no de forma aleatoria.
# La razón: en un problema real siempre predices el futuro con datos del pasado.
# Un split aleatorio mezclaría años y daría una evaluación irreal.
train = df[df["yearID"] <= 2010]
val   = df[(df["yearID"] > 2010) & (df["yearID"] <= 2018)]
test  = df[df["yearID"] > 2018]

# Excluimos playerID (no es una estadística) y yearID (ya lo usamos para el split).
FEATURES = ["G", "AB", "R", "H", "2B", "3B", "HR", "RBI", "SB", "CS", "BB", "SO",
            "IBB", "HBP", "SH", "SF", "GIDP", "AVG", "OBP", "SLG", "OPS", "ISO", "BB_rate", "K_rate"]

X_train, y_train = train[FEATURES], train["is_allstar"]
X_val,   y_val   = val[FEATURES],   val["is_allstar"]
X_test,  y_test  = test[FEATURES],  test["is_allstar"]

print(f"Train: {len(X_train):,} filas | Val: {len(X_val):,} | Test: {len(X_test):,}")
print()


# --- Escalado ---
# La Regresión Logística es sensible a la magnitud de las variables.
# StandardScaler transforma cada feature a media=0 y desviación estándar=1.
# IMPORTANTE: el scaler se ajusta SOLO con train. Si lo ajustáramos con todo el dataset,
# el modelo "vería" información de años futuros durante el entrenamiento (data leakage).
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)   # aprende la escala del train
X_val_s   = scaler.transform(X_val)         # aplica esa misma escala, sin reaprender
X_test_s  = scaler.transform(X_test)


# --- Entrenamiento ---
# class_weight='balanced' compensa el desbalance de clases (solo ~11% son All-Stars).
# Sin esto, el modelo predice casi siempre 0 y obtiene 89% de accuracy sin aprender nada.

# Regresión Logística: C=0.01 aplica regularización fuerte.
# Features como OPS, OBP y SLG están correlacionadas entre sí, y regularizar evita
# que el modelo les asigne pesos extremos a features redundantes.
lr = LogisticRegression(C=0.01, class_weight="balanced", max_iter=1000, random_state=42)
lr.fit(X_train_s, y_train)

# Random Forest: max_depth=10 limita el crecimiento de los árboles.
# Sin límite, los árboles memorizan el train y en test solo predicen All-Star cuando
# el patrón es idéntico al entrenamiento — recall bajaba a 16% sin este parámetro.
rf = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=2,
                             class_weight="balanced", random_state=42, n_jobs=-1)
rf.fit(X_train_s, y_train)


# --- Evaluación ---
# No usamos accuracy porque con 89% de negativos, predecir siempre 0 da 89% de accuracy.
# Usamos F1 (balance entre precision y recall) y ROC-AUC (capacidad de separación).
def evaluar(nombre, modelo, X, y):
    y_pred = modelo.predict(X)
    y_prob = modelo.predict_proba(X)[:, 1]

    auc       = roc_auc_score(y, y_prob)
    f1        = f1_score(y, y_pred)
    precision = precision_score(y, y_pred)
    recall    = recall_score(y, y_pred)
    cm        = confusion_matrix(y, y_pred)
    tp        = cm[1, 1]
    total_pos = cm[1, 0] + cm[1, 1]   # FN + TP = todos los All-Stars reales

    print(f"=== {nombre} ===")
    print(f"  All-Stars detectados:     {tp} de {total_pos}  →  {recall:.0%} (recall)")
    print(f"  Precisión al predecir:    {precision:.0%} de acierto cuando dice All-Star (precision)")
    print(f"  Balance general (F1):     {f1:.2f}")
    print(f"  Capacidad de separación:  ROC-AUC = {auc:.4f}")
    print()
    return f1, auc

print("=" * 55)
print("VALIDACIÓN (2011-2018)")
print("=" * 55)
f1_lr, auc_lr = evaluar("REGRESIÓN LOGÍSTICA", lr, X_val_s, y_val)
f1_rf, auc_rf = evaluar("RANDOM FOREST",       rf, X_val_s, y_val)


# --- Importancia de features (Random Forest) ---
# Random Forest calcula qué tan útil fue cada feature para tomar decisiones en los árboles.
print("=== TOP-10 FEATURES — RANDOM FOREST ===")
importances = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
for feat, imp in importances.head(10).items():
    print(f"  {feat:<10} {imp:.4f}")
print()


# --- Selección del mejor modelo y evaluación en test ---
# Comparamos usando F1 + AUC como criterio combinado.
# El conjunto de test se toca UNA SOLA VEZ aquí al final para reportar el resultado real.
# Usarlo antes sesgaría la evaluación — estaríamos ajustando decisiones con datos de test.
mejor_nombre = "RANDOM FOREST" if (f1_rf + auc_rf) >= (f1_lr + auc_lr) else "REGRESIÓN LOGÍSTICA"
mejor_modelo = rf if mejor_nombre == "RANDOM FOREST" else lr

print("=" * 55)
print(f"MEJOR MODELO EN TEST: {mejor_nombre}")
print("=" * 55)
evaluar(mejor_nombre, mejor_modelo, X_test_s, y_test)


# --- Guardar modelo y scaler ---
# Guardamos con pickle para no tener que reentrenar cada vez que queramos predecir.
# El scaler se guarda junto al modelo porque los datos nuevos deben escalarse
# exactamente igual que los datos de entrenamiento.
with open("modelo.pkl", "wb") as f:
    pickle.dump(mejor_modelo, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Modelo guardado: modelo.pkl")
print("Scaler guardado: scaler.pkl")
