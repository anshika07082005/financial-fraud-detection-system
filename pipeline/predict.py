import joblib
import pandas as pd
from pipeline.preprocess import preprocess

model = joblib.load("models/model.pkl")

def predict(data):
    df = pd.DataFrame([data])
    df = preprocess(df)
    result = model.predict(df)
    return int(result[0])
