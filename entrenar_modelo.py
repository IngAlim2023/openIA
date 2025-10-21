from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware
from sklearn.linear_model import LogisticRegression


#Cargar el dataset:
df= pd.read_csv("estres_dataset.csv")
x=df.drop("nivel_estres", axis=1)
y= df["nivel_estres"]

model= LogisticRegression(max_iter=1000)
model.fit(x,y)


with open("modelo_estres.pkl","wb") as f:
    pickle.dump(model,f)
    
print("Modelo entrenado y guardado")