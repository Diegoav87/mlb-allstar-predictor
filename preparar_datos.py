import pandas as pd

# Cargamos los dos CSVs del Lahman Database.
# Nunca los modificamos — son la fuente original de datos.
batting = pd.read_csv("Batting.csv")
allstar = pd.read_csv("AllstarFull.csv")


# --- Agregar stints ---
# Un jugador traspasado a media temporada aparece con una fila por equipo (stint).
# Necesitamos una sola fila por jugador-año con sus stats totales, así que sumamos.
cols_stats = ["G", "AB", "R", "H", "2B", "3B", "HR", "RBI",
              "SB", "CS", "BB", "SO", "IBB", "HBP", "SH", "SF", "GIDP"]

batting_agg = batting.groupby(["playerID", "yearID"], as_index=False)[cols_stats].sum()


# --- Filtrar datos ---
# 1969+: primer año del béisbol moderno (juego divisional, mound estandarizado).
#        Datos anteriores representan una era muy distinta y añadirían ruido.
# AB >= 100: elimina pitchers (que casi no batean) y jugadores de banca profunda
#            sin suficiente muestra estadística. Evita necesitar la tabla Fielding.
batting_f = batting_agg[
    (batting_agg["yearID"] >= 1969) & (batting_agg["AB"] >= 100)
].copy()


# --- Preparar el target (is_allstar) ---
# AllstarFull tiene duplicados en 1959-1962 porque ese período tuvo 2 juegos por año.
# Hacemos drop_duplicates para que cada jugador-año cuente como un solo All-Star.
allstars = allstar[["playerID", "yearID"]].drop_duplicates()
allstars = allstars[allstars["yearID"] >= 1969].copy()
allstars["is_allstar"] = 1


# --- Left join para crear la columna objetivo ---
# Usamos left join para conservar TODOS los bateadores, no solo los All-Stars.
# Los que no aparecen en allstars quedan con NaN, que llenamos con 0.
# Un inner join eliminaría todos los ejemplos negativos y el modelo no aprendería nada.
df = batting_f.merge(allstars, on=["playerID", "yearID"], how="left")
df["is_allstar"] = df["is_allstar"].fillna(0).astype(int)


# --- Feature engineering ---
# Las stats crudas (H, HR...) no normalizan por oportunidad.
# Un jugador con 150 hits en 600 AB no es igual a uno con 150 hits en 450 AB.
# Estas métricas sabermétricas capturan eficiencia, no solo volumen.
singles = df["H"] - df["2B"] - df["3B"] - df["HR"]

df["AVG"]     = df["H"] / df["AB"]                                          # hits por turno al bate
df["OBP"]     = (df["H"] + df["BB"] + df["HBP"]) / (df["AB"] + df["BB"] + df["HBP"] + df["SF"])  # tasa de llegar a base
df["SLG"]     = (singles + 2*df["2B"] + 3*df["3B"] + 4*df["HR"]) / df["AB"]  # bases totales por turno
df["OPS"]     = df["OBP"] + df["SLG"]                                       # métrica combinada más usada hoy
df["ISO"]     = df["SLG"] - df["AVG"]                                       # poder puro (excluye sencillos)
df["BB_rate"] = df["BB"] / (df["AB"] + df["BB"])                            # disciplina en el plato
df["K_rate"]  = df["SO"] / df["AB"]                                         # tendencia a poncharse


# --- Verificación del dataset final ---
print("=" * 50)
print("DATASET FINAL")
print("=" * 50)
print(f"Shape: {df.shape}")
print()

total = len(df)
allstar_count = df["is_allstar"].sum()
print(f"All-Stars  (1): {allstar_count:,}  ({allstar_count/total*100:.1f}%)")
print(f"No All-Star(0): {total - allstar_count:,}  ({(total - allstar_count)/total*100:.1f}%)")
print()

nulls = df.isnull().sum()
print("Nulos por columna:")
print(nulls[nulls > 0] if nulls.sum() > 0 else "  Ninguno")
print()

train = df[df["yearID"] <= 2010]
val   = df[(df["yearID"] > 2010) & (df["yearID"] <= 2018)]
test  = df[df["yearID"] > 2018]
print("Split temporal:")
print(f"  Train (1969-2010): {len(train):,} filas | All-Stars: {train['is_allstar'].sum()}")
print(f"  Val   (2011-2018): {len(val):,} filas | All-Stars: {val['is_allstar'].sum()}")
print(f"  Test  (2019-2025): {len(test):,} filas | All-Stars: {test['is_allstar'].sum()}")
print()

print("Rangos de estadísticas derivadas:")
for col in ["AVG", "OBP", "SLG", "OPS", "ISO", "BB_rate", "K_rate"]:
    print(f"  {col:<8} min={df[col].min():.3f}  max={df[col].max():.3f}  mean={df[col].mean():.3f}")


# --- Exportar ---
df.to_csv("dataset_final.csv", index=False)
print()
print("Guardado: dataset_final.csv")
