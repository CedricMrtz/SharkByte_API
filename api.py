from fastapi import FastAPI
from pydantic import BaseModel
from predict_shark import predecir_tiburon
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En producción cámbialo a tu dominio real
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class InputData(BaseModel):
    id: int
    lat: float
    lon: float
    hour: int
    month: int
    sst: float
    chl: float

@app.post("/predict")
def predict(data: InputData):
    result = predecir_tiburon(data.id, data.lat, data.lon, data.hour, data.month, data.sst, data.chl)
    return result
