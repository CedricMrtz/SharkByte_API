import joblib
import pandas as pd

# Cargar modelos entrenados
models_move = joblib.load("models_move.pkl")
models_env = joblib.load("models_env.pkl")

def predecir_tiburon(id_tiburon, lat, lon, hour, month, sst_current, chl_current):
    if id_tiburon not in models_move:
        raise ValueError(f"No existe modelo entrenado para el ID {id_tiburon}")

    move_model = models_move[id_tiburon]
    env_model = models_env[id_tiburon]

    X_pred_move = pd.DataFrame([[lat, lon, sst_current, chl_current, hour, month]],
                               columns=["Lat", "Lon", "SST_asignado", "Clorofila_asignada", "hour", "Mes"])
    lat_next, lon_next = move_model.predict(X_pred_move)[0]

    X_pred_env = pd.DataFrame([[lat_next, lon_next, hour, month]],
                              columns=["lat_next", "lon_next", "hour", "Mes"])
    sst_next, chl_next = env_model.predict(X_pred_env)[0]

    return {
        "id": id_tiburon,
        "lat_next": float(lat_next),
        "lon_next": float(lon_next),
        "sst_next": float(sst_next),
        "chl_next": float(chl_next)
    }
