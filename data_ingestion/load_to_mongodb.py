import pandas as pd
from utils.db import collection

df = pd.read_csv("data.csv")
data = df.to_dict(orient="records")
collection.insert_many(data)
print("Data inserted into MongoDB")
