import pandas as pd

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

print(X.head())
print(y.head())