import pandas as pd
from sklearn.tree import DecisionTreeRegressor

home_data = pd.read_csv("data/train.csv")

features = [
    "LotArea",
    "YearBuilt",
    "1stFlrSF",
    "2ndFlrSF",
    "FullBath",
    "BedroomAbvGr",
    "TotRmsAbvGrd"
]

X = home_data[features]
y = home_data["SalePrice"]

model = DecisionTreeRegressor(random_state=1)

model.fit(X, y)

predictions = model.predict(X)

print(predictions[:5])