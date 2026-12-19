import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib 

df=pd.read_csv("data.csv")


x=df[["hours"]]
y=df["marks"]

model=LinearRegression()
model.fit(x,y)
joblib.dump(model,"model.pkl")
print("model trained succesfully")
