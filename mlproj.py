# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import pandas as pd

data = pd.read_csv("/sample_data/house_prices.csv")
print(data.head())



print(data.info())
print(data.describe())
print(data.isnull().sum())

sns.pairplot(data)
plt.show()

X = data[['sqft_living', 'bedrooms', 'bathrooms']]
y = data['price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R² Score:", r2)

results = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_pred
})

print(results.head())

plt.scatter(y_test, y_pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()

new_house = [[2000, 4, 3]]
predicted_price = model.predict(new_house)

print("Predicted House Price:", predicted_price[0])

import joblib
joblib.dump(model, "house_price_model.pkl")

loaded_model = joblib.load("house_price_model.pkl")