import pandas as pd
import sys

if len(sys.argv) != 3:
    print("Uso: python buscar_jugador.py <playerID> <yearID>")
    print("Ejemplo: python buscar_jugador.py troutmi01 2019")
    sys.exit(1)

player_id = sys.argv[1]
year_id   = int(sys.argv[2])

# Buscamos en el dataset limpio (ya con stints agregados y filtros aplicados).
df   = pd.read_csv("dataset_final.csv")
fila = df[(df["playerID"] == player_id) & (df["yearID"] == year_id)]

if fila.empty:
    print(f"No se encontró {player_id} en {year_id}.")
    print("Verifica el playerID y que el año esté entre 1969-2025 con AB >= 100.")
    sys.exit(1)

f           = fila.iloc[0]
era_allstar = "ALL-STAR ★" if f["is_allstar"] == 1 else "No All-Star"

# Imprimimos el dict en el formato exacto de predecir.py para poder copiarlo y pegarlo.
print(f"\n# {player_id} — {year_id} — {era_allstar}")
print('jugador = {')
print(f'    "nombre": "{player_id} ({year_id})",')
for col in ["G", "AB", "R", "H", "2B", "3B", "HR", "RBI",
            "SB", "CS", "BB", "SO", "IBB", "HBP", "SH", "SF", "GIDP"]:
    print(f'    "{col}":{"":>6}{int(f[col])},')
print('}')
