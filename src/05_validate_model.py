import pandas as pd

from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


# -------------------------
# 1. データ読み込み
# -------------------------

home_data = pd.read_csv("data/train.csv")


# -------------------------
# 2. 正解データ y
# -------------------------

y = home_data["SalePrice"]


# -------------------------
# 3. 特徴量 X
# -------------------------

feature_names = [
    "LotArea",
    "YearBuilt",
    "1stFlrSF",
    "2ndFlrSF",
    "FullBath",
    "BedroomAbvGr",
    "TotRmsAbvGrd"
]

X = home_data[feature_names]


# -------------------------
# 4. 学習用・検証用に分割
# -------------------------

train_X, val_X, train_y, val_y = train_test_split(
    X,
    y,
    random_state=1
)


# -------------------------
# 5. モデル作成
# -------------------------

model = DecisionTreeRegressor(
    random_state=1
)


# -------------------------
# 6. 学習
# -------------------------

model.fit(train_X, train_y)


# -------------------------
# 7. 検証データを予測
# -------------------------

val_predictions = model.predict(val_X)


# -------------------------
# 8. 予測と正解を比較
# -------------------------

print("予測値")
print(val_predictions[:5])

print()

print("実際の価格")
print(val_y.head())


# -------------------------
# 9. MAEを計算
# -------------------------

val_mae = mean_absolute_error(
    val_y,
    val_predictions
)

print()
print("MAE:", val_mae)