import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor


# =========================
# 1. データ読み込み
# =========================

home_data = pd.read_csv("data/train.csv")


# =========================
# 2. 正解データ y
# =========================

y = home_data["SalePrice"]


# =========================
# 3. 特徴量 X
# =========================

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


# =========================
# 4. 学習用・検証用に分割
# =========================

train_X, val_X, train_y, val_y = train_test_split(
    X,
    y,
    random_state=1
)


# =========================
# 5. Decision Tree
# =========================

tree_model = DecisionTreeRegressor(
    max_leaf_nodes=100,
    random_state=1
)

tree_model.fit(train_X, train_y)

tree_predictions = tree_model.predict(val_X)

tree_mae = mean_absolute_error(
    val_y,
    tree_predictions
)


# =========================
# 6. Random Forest
# =========================

forest_model = RandomForestRegressor(
    random_state=1
)

forest_model.fit(train_X, train_y)

forest_predictions = forest_model.predict(val_X)

forest_mae = mean_absolute_error(
    val_y,
    forest_predictions
)


# =========================
# 7. 結果を比較
# =========================

print("Decision Tree MAE:")
print(tree_mae)

print()

print("Random Forest MAE:")
print(forest_mae)