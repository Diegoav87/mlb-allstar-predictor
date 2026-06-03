import pandas as pd

# ── 1. Cargar CSVs originales ──────────────────────────────────────────────────
batting = pd.read_csv("Batting.csv")
allstar = pd.read_csv("AllstarFull.csv")

# ── 2. Agregar Batting por (playerID, yearID) ──────────────────────────────────
# Si un jugador fue traspasado, tiene varias filas (stints) por año → sumarlas
cols_stats = [
    "G",
    "AB",
    "R",
    "H",
    "2B",
    "3B",
    "HR",
    "RBI",
    "SB",
    "CS",
    "BB",
    "SO",
    "IBB",
    "HBP",
    "SH",
    "SF",
    "GIDP",
]
batting_agg = batting.groupby(["playerID", "yearID"], as_index=False)[cols_stats].sum()

# ── 3. Filtros ─────────────────────────────────────────────────────────────────
# 1969+: béisbol moderno (divisional, post-integración, mound estandarizado)
# AB >= 100: elimina pitchers y banca profunda
batting_f = batting_agg[
    (batting_agg["yearID"] >= 1969) & (batting_agg["AB"] >= 100)
].copy()

# ── 4. Preparar target desde AllstarFull ──────────────────────────────────────
# Deduplicar: en 1959-1962 hubo 2 juegos por año → filas duplicadas por jugador
allstars = allstar[["playerID", "yearID"]].drop_duplicates()
allstars = allstars[allstars["yearID"] >= 1969].copy()
allstars["is_allstar"] = 1

# ── 5. Left join ───────────────────────────────────────────────────────────────
# Todos los bateadores quedan; los que aparecen en AllstarFull reciben 1, el resto 0
df = batting_f.merge(allstars, on=["playerID", "yearID"], how="left")
df["is_allstar"] = df["is_allstar"].fillna(0).astype(int)

# ── 6. Feature engineering ─────────────────────────────────────────────────────
singles = df["H"] - df["2B"] - df["3B"] - df["HR"]

df["AVG"] = df["H"] / df["AB"]
df["OBP"] = (df["H"] + df["BB"] + df["HBP"]) / (
    df["AB"] + df["BB"] + df["HBP"] + df["SF"]
)
df["SLG"] = (singles + 2 * df["2B"] + 3 * df["3B"] + 4 * df["HR"]) / df["AB"]
df["OPS"] = df["OBP"] + df["SLG"]
df["ISO"] = df["SLG"] - df["AVG"]
df["BB_rate"] = df["BB"] / (df["AB"] + df["BB"])
df["K_rate"] = df["SO"] / df["AB"]

# ── 7. Verificación ────────────────────────────────────────────────────────────
print("=" * 50)
print("DATASET FINAL")
print("=" * 50)
print(f"Shape: {df.shape}")
print()

total = len(df)
allstar_count = df["is_allstar"].sum()
print(f"All-Stars  (1): {allstar_count:,}  ({allstar_count/total*100:.1f}%)")
print(
    f"No All-Star(0): {total - allstar_count:,}  ({(total - allstar_count)/total*100:.1f}%)"
)
print()

print("Nulos por columna:")
nulls = df.isnull().sum()
print(nulls[nulls > 0] if nulls.sum() > 0 else "  Ninguno")
print()

train = df[df["yearID"] <= 2010]
val = df[(df["yearID"] > 2010) & (df["yearID"] <= 2018)]
test = df[df["yearID"] > 2018]
print("Split temporal:")
print(
    f"  Train (1969-2010): {len(train):,} filas | All-Stars: {train['is_allstar'].sum()}"
)
print(f"  Val   (2011-2018): {len(val):,} filas | All-Stars: {val['is_allstar'].sum()}")
print(
    f"  Test  (2019-2025): {len(test):,} filas | All-Stars: {test['is_allstar'].sum()}"
)
print()

print("Estadísticas derivadas (muestra de rangos):")
for col in ["AVG", "OBP", "SLG", "OPS", "ISO", "BB_rate", "K_rate"]:
    print(
        f"  {col:<8} min={df[col].min():.3f}  max={df[col].max():.3f}  mean={df[col].mean():.3f}"
    )

# ── 8. Exportar ────────────────────────────────────────────────────────────────
df.to_csv("dataset_final.csv", index=False)
print()
print("Guardado: dataset_final.csv")
