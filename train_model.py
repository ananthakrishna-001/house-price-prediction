import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle
data = {
    "sqft": [1000, 1500, 1800, 2500, 1200, 2200, 3000, 3500],
    "bedrooms": [2, 3, 3, 4, 2, 4, 4, 5],
    "age": [10, 5, 20, 2, 15, 7, 3, 1],
    "price": [150000, 200000, 240000, 350000, 160000, 320000, 400000, 480000]
}
df = pd.DataFrame(data)
X = df[["sqft", "bedrooms", "age"]]
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
with open("house_price_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Model trained and saved as house_price_model.pkl!")