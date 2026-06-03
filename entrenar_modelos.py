import pandas as pd
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# ── 1. Cargar dataset ──────────────────────────────────────────────────────────
df = pd.read_csv('dataset_final.csv')

# ── 2. Split temporal ──────────────────────────────────────────────────────────
train = df[df['yearID'] <= 2010]
val   = df[(df['yearID'] > 2010) & (df['yearID'] <= 2018)]
test  = df[df['yearID'] > 2018]

FEATURES = ['G','AB','R','H','2B','3B','HR','RBI','SB','CS','BB','SO',
            'IBB','HBP','SH','SF','GIDP','AVG','OBP','SLG','OPS','ISO','BB_rate','K_rate']

X_train, y_train = train[FEATURES], train['is_allstar']
X_val,   y_val   = val[FEATURES],   val['is_allstar']
X_test,  y_test  = test[FEATURES],  test['is_allstar']

print(f"Train: {len(X_train):,} filas | Val: {len(X_val):,} | Test: {len(X_test):,}")
print()

# ── 3. Escalar (fit solo en train) ─────────────────────────────────────────────
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)

# ── 4. Regresión Logística ─────────────────────────────────────────────────────
lr = LogisticRegression(C=0.01, class_weight='balanced', max_iter=1000, random_state=42)
lr.fit(X_train_s, y_train)

# ── 5. Random Forest ───────────────────────────────────────────────────────────
rf = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=2, class_weight='balanced', random_state=42, n_jobs=-1)
rf.fit(X_train_s, y_train)

# ── 6. Evaluación en validación ────────────────────────────────────────────────
def evaluar(nombre, modelo, X, y):
    y_pred = modelo.predict(X)
    y_prob = modelo.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, y_prob)
    f1_allstar = float(classification_report(y, y_pred, output_dict=True)['1']['f1-score'])

    print(f"=== {nombre} ===")
    print("Matriz de confusión:")
    cm = confusion_matrix(y, y_pred)
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"  FN={cm[1,0]}  TP={cm[1,1]}")
    print()
    print(classification_report(y, y_pred, target_names=['No All-Star','All-Star']))
    print(f"ROC-AUC: {auc:.4f}")
    print()
    return f1_allstar, auc

print("=" * 55)
print("VALIDACIÓN (2011-2018)")
print("=" * 55)
f1_lr, auc_lr = evaluar("REGRESIÓN LOGÍSTICA", lr, X_val_s, y_val)
f1_rf, auc_rf = evaluar("RANDOM FOREST", rf, X_val_s, y_val)

# ── 7. Importancia de features (Random Forest) ─────────────────────────────────
print("=== TOP-10 FEATURES — RANDOM FOREST ===")
importances = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
for feat, imp in importances.head(10).items():
    print(f"  {feat:<10} {imp:.4f}")
print()

# ── 8. Mejor modelo en test ────────────────────────────────────────────────────
mejor_nombre = "RANDOM FOREST" if (f1_rf + auc_rf) >= (f1_lr + auc_lr) else "REGRESIÓN LOGÍSTICA"
mejor_modelo = rf if mejor_nombre == "RANDOM FOREST" else lr

print("=" * 55)
print(f"MEJOR MODELO EN TEST: {mejor_nombre}")
print("=" * 55)
evaluar(mejor_nombre, mejor_modelo, X_test_s, y_test)

# ── 9. Guardar modelo y scaler ─────────────────────────────────────────────────
with open('modelo.pkl', 'wb') as f:
    pickle.dump(mejor_modelo, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Modelo guardado: modelo.pkl")
print("Scaler guardado: scaler.pkl")
