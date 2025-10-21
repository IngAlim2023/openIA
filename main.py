import json
from fastapi import FastAPI
from openai import OpenAI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import os
from pydantic import BaseModel


load_dotenv()
client=OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app= FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]

)
@app.get("/")
def read_root():
    return{"message":"Hola mundo"}

class DatosEntrada(BaseModel):
    edad:int
    horas_sueno:float
    horas_trabajo: float
    nivel_ansiedad:float

@app.post("/predecir")
def predecir(datos:DatosEntrada):
    try:
        prompt= f"""Eres un asistente médico. 
        Con base en los siguientes datos de un paciente:
        - Edad: {datos.edad} años
        - Horas de sueño diarias: {datos.horas_sueno}
        - Horas de trabajo diarias: {datos.horas_trabajo}
        - Nivel de ansiedad (1 a 10): {datos.nivel_ansiedad}
        Clasifica el nivel de estrés en una escala de 0=bajo, 1=moderado y 2=alto.
        Responde con una sola actividad recomendada según el nivel de estrés."""

        response=client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"user", "content":prompt}],
            temperature=0
        )
        resultado = response.choices[0].message.content.strip()
        return {"actividad_estres": resultado}
        
    except Exception as e:
        return {"Error": "Error interno", "detalles":str(e)}

class DatosTriage(BaseModel):
    sintomas: str  # síntomas descritos en texto

@app.post("/triaje")
def triaje(datos: DatosTriage):
    try:
        prompt = f"""
            Eres un asistente médico experto en clasificación de triaje.
            Recibirás una descripción de los síntomas de un paciente y deberás asignar un nivel de triaje del 1 al 5, 
            donde 1 es leve y puede esperar, y 5 es una emergencia crítica que requiere atención inmediata.

            Síntomas del paciente: {datos.sintomas}

            Responde en el siguiente formato JSON:
            {{
            "nivel_triaje": <número del 1 al 5>,
            "justificacion": "<breve explicación médica>",
            "recomendacion": "<acción recomendada>"
            }}
        """

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )

        resultado_str = response.choices[0].message.content.strip()
        # Convertir texto JSON a diccionario
        resultado_dict = json.loads(resultado_str)

        return {
            "nivel_triaje": resultado_dict.get("nivel_triaje"),
            "justificacion": resultado_dict.get("justificacion"),
            "recomendacion": resultado_dict.get("recomendacion")
        }

    except Exception as e:
        return {"Error": "Error interno", "detalles": str(e)}