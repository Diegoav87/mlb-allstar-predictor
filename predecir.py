import pickle
import pandas as pd

# ── Cargar modelo y scaler guardados ──────────────────────────────────────────
with open('modelo.pkl', 'rb') as f:
    modelo = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# ── Stats del jugador a predecir ──────────────────────────────────────────────
# Cambia estos valores por los del jugador que quieras evaluar
jugador = {
    'nombre': 'Jugador de ejemplo',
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

# ── Calcular features derivadas ───────────────────────────────────────────────
AB  = jugador['AB']
H   = jugador['H']
BB  = jugador['BB']
HBP = jugador['HBP']
SF  = jugador['SF']
SO  = jugador['SO']

singles = H - jugador['2B'] - jugador['3B'] - jugador['HR']

jugador['AVG']     = H / AB
jugador['OBP']     = (H + BB + HBP) / (AB + BB + HBP + SF)
jugador['SLG']     = (singles + 2*jugador['2B'] + 3*jugador['3B'] + 4*jugador['HR']) / AB
jugador['OPS']     = jugador['OBP'] + jugador['SLG']
jugador['ISO']     = jugador['SLG'] - jugador['AVG']
jugador['BB_rate'] = BB / (AB + BB)
jugador['K_rate']  = SO / AB

# ── Preparar input para el modelo ─────────────────────────────────────────────
FEATURES = ['G','AB','R','H','2B','3B','HR','RBI','SB','CS','BB','SO',
            'IBB','HBP','SH','SF','GIDP','AVG','OBP','SLG','OPS','ISO','BB_rate','K_rate']

X = pd.DataFrame([jugador])[FEATURES]
X_scaled = scaler.transform(X)

# ── Predecir ──────────────────────────────────────────────────────────────────
probabilidad = modelo.predict_proba(X_scaled)[0][1]
prediccion   = modelo.predict(X_scaled)[0]

# ── Mostrar resultado ─────────────────────────────────────────────────────────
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
print()
print("Stats clave:")
print(f"  AVG: {jugador['AVG']:.3f}  OBP: {jugador['OBP']:.3f}  SLG: {jugador['SLG']:.3f}  OPS: {jugador['OPS']:.3f}")
