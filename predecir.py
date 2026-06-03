import pickle
import pandas as pd

# Cargamos el modelo y el scaler que fueron guardados por entrenar_modelos.py.
# El scaler es necesario porque el modelo fue entrenado con datos escalados —
# si no escalamos igual aquí, las predicciones serán incorrectas.
with open("modelo.pkl", "rb") as f:
    modelo = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)


# --- Stats del jugador ---
# Cambia estos valores por los del jugador que quieras evaluar.
# Puedes obtener el dict de cualquier jugador del dataset con:
#   python buscar_jugador.py <playerID> <año>
jugador = {
    "nombre": "judgeaa01 (2019)",
    "G":    102,
    "AB":   378,
    "R":     75,
    "H":    103,
    "2B":    18,
    "3B":     1,
    "HR":    27,
    "RBI":   55,
    "SB":     3,
    "CS":     2,
    "BB":    64,
    "SO":   141,
    "IBB":    4,
    "HBP":    3,
    "SH":     0,
    "SF":     1,
    "GIDP":  11,
}


# --- Calcular estadísticas derivadas ---
# El modelo fue entrenado con estas métricas calculadas, así que debemos calcularlas
# aquí también antes de pasarle los datos.
AB  = jugador["AB"]
H   = jugador["H"]
BB  = jugador["BB"]
HBP = jugador["HBP"]
SF  = jugador["SF"]
SO  = jugador["SO"]

singles = H - jugador["2B"] - jugador["3B"] - jugador["HR"]

jugador["AVG"]     = H / AB
jugador["OBP"]     = (H + BB + HBP) / (AB + BB + HBP + SF)
jugador["SLG"]     = (singles + 2*jugador["2B"] + 3*jugador["3B"] + 4*jugador["HR"]) / AB
jugador["OPS"]     = jugador["OBP"] + jugador["SLG"]
jugador["ISO"]     = jugador["SLG"] - jugador["AVG"]
jugador["BB_rate"] = BB / (AB + BB)
jugador["K_rate"]  = SO / AB


# --- Predecir ---
# Convertimos el dict a DataFrame, escalamos y obtenemos la probabilidad.
# predict_proba devuelve [prob_clase_0, prob_clase_1] — nos quedamos con la segunda.
FEATURES = ["G", "AB", "R", "H", "2B", "3B", "HR", "RBI", "SB", "CS", "BB", "SO",
            "IBB", "HBP", "SH", "SF", "GIDP", "AVG", "OBP", "SLG", "OPS", "ISO", "BB_rate", "K_rate"]

X        = pd.DataFrame([jugador])[FEATURES]
X_scaled = scaler.transform(X)

probabilidad = modelo.predict_proba(X_scaled)[0][1]


# --- Mostrar resultado ---
print("=" * 45)
print(f"Jugador: {jugador['nombre']}")
print("=" * 45)
print(f"Probabilidad de ser All-Star: {probabilidad:.1%}")
print()

if probabilidad >= 0.70:
    nivel = "MUY PROBABLE All-Star — estadísticas de élite"
elif probabilidad >= 0.50:
    nivel = "PROBABLE All-Star — en zona de incertidumbre"
elif probabilidad >= 0.30:
    nivel = "POCO PROBABLE — buen jugador pero no de All-Star"
else:
    nivel = "NO All-Star — stats por debajo del nivel requerido"

print(f"Predicción: {nivel}")


# --- Percentiles vs histórico ---
# Comparamos cada stat del jugador contra todos los bateadores con AB >= 100
# desde 1969. El percentil indica qué porcentaje de jugadores históricos quedó por debajo.
# K_rate es la excepción: un percentil alto aquí es malo (más ponches).
df_hist = pd.read_csv("dataset_final.csv")

STATS_PERCENTIL = ["OPS", "HR", "RBI", "SLG", "AVG", "OBP", "BB_rate", "K_rate"]

percentiles = {}
for stat in STATS_PERCENTIL:
    percentiles[stat] = (df_hist[stat] < jugador[stat]).mean() * 100

print()
print("Percentiles vs todos los bateadores (1969-2025):")
for stat, pct in percentiles.items():
    barra = "█" * int(pct / 10) + "░" * (10 - int(pct / 10))
    print(f"  {stat:<10} {barra}  {pct:5.1f}%")

# Fortalezas: top 3 stats por percentil (excluimos K_rate porque ponches altos son malos)
sin_krate  = {s: p for s, p in percentiles.items() if s != "K_rate"}
fortalezas = sorted(sin_krate, key=sin_krate.get, reverse=True)[:3]

# Áreas de mejora: stats bajo el percentil 60, más K_rate si supera el 70
areas = [s for s, p in sin_krate.items() if p < 60]
if percentiles["K_rate"] > 70:
    areas.append("K_rate (ponches altos)")

print()
if fortalezas:
    print(f"Fortalezas:       {', '.join(fortalezas)}")
if areas:
    print(f"Áreas de mejora:  {', '.join(areas)}")
else:
    print("Áreas de mejora:  ninguna destacada — perfil de élite completo")
