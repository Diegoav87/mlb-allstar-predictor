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

# ── Percentiles vs histórico 1969-2025 ───────────────────────────────────────
df_hist = pd.read_csv('dataset_final.csv')

STATS_PERCENTIL = ['OPS', 'HR', 'RBI', 'SLG', 'AVG', 'OBP', 'BB_rate', 'K_rate']

percentiles = {}
for stat in STATS_PERCENTIL:
    percentiles[stat] = (df_hist[stat] < jugador[stat]).mean() * 100

print()
print("Percentiles vs todos los bateadores (1969-2025):")
for stat, pct in percentiles.items():
    barra = "█" * int(pct / 10) + "░" * (10 - int(pct / 10))
    print(f"  {stat:<10} {barra}  {pct:5.1f}%")

# Fortalezas: top 3 stats por percentil (excluyendo K_rate — ponches altos son malos)
sin_krate = {s: p for s, p in percentiles.items() if s != 'K_rate'}
fortalezas = sorted(sin_krate, key=sin_krate.get, reverse=True)[:3]

# Áreas de mejora: stats por debajo del percentil 60, más K_rate si está alto
areas = [s for s, p in sin_krate.items() if p < 60]
if percentiles['K_rate'] > 70:
    areas.append('K_rate (ponches altos)')

print()
if fortalezas:
    print(f"Fortalezas:       {', '.join(fortalezas)}")
if areas:
    print(f"Áreas de mejora:  {', '.join(areas)}")
else:
    print("Áreas de mejora:  ninguna destacada — perfil de élite completo")
