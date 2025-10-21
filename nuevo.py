from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Configurar CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cargar el modelo entrenado
with open("modelo_estres.pkl", "rb") as f:
    model = pickle.load(f)


class DatosEntrada(BaseModel):
    edad: int
    horas_sueno: float
    horas_trabajo: float
    nivel_ansiedad: float


@app.post("/predecir")
def predecir(datos: DatosEntrada):
    try:
       
        x = pd.DataFrame([datos.dict()])
        prediccion = model.predict(x)[0]
        
        return {"nivel_estres": int(prediccion)}
    except Exception as e:
        return {"error": str(e)}