import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import numpy as np
data=pd.read_csv(r"C:\Users\Avina\Downloads\Tamil_movies_dataset.csv")
print(data.head())
X=data[["movie_rating","content_rating"]]
y=data[["Hero_Rating"]]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model=LinearRegression()
model.fit(X_train,y_train)     # training step
y_pred = model.predict(X_test)
plt.scatter(y_test,y_pred)
plt.xlabel("Hero Rating")
plt.ylabel("predicted hero rating")
plt.title("hero vs predicted")
plt.show()




