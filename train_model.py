import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("seguimiento_con_datos_ambientales.csv")

# --- Preprocesamiento ---
for col in ["SST_asignado", "Clorofila_asignada"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["SST_asignado", "Clorofila_asignada"])
df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
df = df.dropna(subset=["datetime"])
df = df.sort_values(["ID", "datetime"]).reset_index(drop=True)

df_uniform = (
    df.groupby("ID")
      .apply(lambda g: g.set_index("datetime")
                        .resample("6H")
                        .interpolate(method="linear")
                        .reset_index())
      .reset_index(drop=True)
)

df_uniform["hour"] = df_uniform["datetime"].dt.hour
df_uniform["Mes"] = df_uniform["datetime"].dt.month

df_uniform["lat_next"] = df_uniform.groupby("ID")["Lat"].shift(-1)
df_uniform["lon_next"] = df_uniform.groupby("ID")["Lon"].shift(-1)
df_uniform["sst_next"] = df_uniform.groupby("ID")["SST_asignado"].shift(-1)
df_uniform["chl_next"] = df_uniform.groupby("ID")["Clorofila_asignada"].shift(-1)
df_uniform = df_uniform.dropna(subset=["lat_next", "lon_next", "sst_next", "chl_next"])

# --- Entrenamiento por tiburón ---
models_move = {}
models_env = {}

for shark_id, group in df_uniform.groupby("ID"):
    if len(group) < 10:
        continue

    X_move = group[["Lat", "Lon", "SST_asignado", "Clorofila_asignada", "hour", "Mes"]]
    y_move = group[["lat_next", "lon_next"]]
    X_env = group[["lat_next", "lon_next", "hour", "Mes"]]
    y_env = group[["sst_next", "chl_next"]]

    move_model = RandomForestRegressor(
        n_estimators=600, max_depth=25, min_samples_split=2, min_samples_leaf=2, random_state=42
    ).fit(X_move, y_move)

    env_model = RandomForestRegressor(
        n_estimators=300, max_depth=20, random_state=42
    ).fit(X_env, y_env)

    models_move[shark_id] = move_model
    models_env[shark_id] = env_model

# --- Guardar modelos ---
joblib.dump(models_move, "models_move.pkl")
joblib.dump(models_env, "models_env.pkl")

print("✅ Modelos entrenados y guardados correctamente.")
