import pandas as pd
import sys

# ── Argumentos ────────────────────────────────────────────────────────────────
if len(sys.argv) != 3:
    print("Uso: python buscar_jugador.py <playerID> <yearID>")
    print("Ejemplo: python buscar_jugador.py troutmi01 2019")
    sys.exit(1)

player_id = sys.argv[1]
year_id   = int(sys.argv[2])

# ── Buscar en dataset_final.csv ───────────────────────────────────────────────
df = pd.read_csv('dataset_final.csv')
fila = df[(df['playerID'] == player_id) & (df['yearID'] == year_id)]

if fila.empty:
    print(f"No se encontró {player_id} en {year_id}.")
    print("Verifica que el playerID sea correcto y que el año esté entre 1969-2025.")
    sys.exit(1)

f = fila.iloc[0]
era_allstar = "ALL-STAR ★" if f['is_allstar'] == 1 else "No All-Star"

# ── Imprimir dict listo para pegar en predecir.py ─────────────────────────────
print(f"\n# {player_id} — {year_id} — {era_allstar}")
print('jugador = {')
print(f"    'nombre': '{player_id} ({year_id})',")
print(f"    'G':    {int(f['G'])},")
print(f"    'AB':   {int(f['AB'])},")
print(f"    'R':    {int(f['R'])},")
print(f"    'H':    {int(f['H'])},")
print(f"    '2B':   {int(f['2B'])},")
print(f"    '3B':   {int(f['3B'])},")
print(f"    'HR':   {int(f['HR'])},")
print(f"    'RBI':  {int(f['RBI'])},")
print(f"    'SB':   {int(f['SB'])},")
print(f"    'CS':   {int(f['CS'])},")
print(f"    'BB':   {int(f['BB'])},")
print(f"    'SO':   {int(f['SO'])},")
print(f"    'IBB':  {int(f['IBB'])},")
print(f"    'HBP':  {int(f['HBP'])},")
print(f"    'SH':   {int(f['SH'])},")
print(f"    'SF':   {int(f['SF'])},")
print(f"    'GIDP': {int(f['GIDP'])},")
print('}')
