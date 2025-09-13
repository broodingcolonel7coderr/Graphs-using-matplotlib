import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import numpy as np
data=pd.read_csv(r"C:\Users\Avina\Downloads\TATAMOTORS_NSE_1995-2025.csv")
print(data.head())
X=data[["Close","PrevClose","Volume","Turnover"]]
y=data["VWAP"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(X_train,y_train)
y_predict=model.predict(X_test)
plt.scatter(y_test,y_predict,alpha=0.6)
plt.show()
