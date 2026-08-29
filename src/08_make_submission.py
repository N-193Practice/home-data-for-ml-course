import pandas as pd

from sklearn.ensemble import RandomForestRegressor


# =========================
# 1. 学習データを読み込む
# =========================

train_data = pd.read_csv("data/train.csv")


# =========================
# 2. 正解データ y
# =========================

y = train_data["SalePrice"]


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

X = train_data[features]


# =========================
# 4. 最終モデルを作る
# =========================

final_model = RandomForestRegressor(
    random_state=1
)


# =========================
# 5. train.csv 全体で学習
# =========================

final_model.fit(X, y)


# =========================
# 6. test.csv を読み込む
# =========================

test_data = pd.read_csv("data/test.csv")


# =========================
# 7. testデータから同じ特徴量を取得
# =========================

test_X = test_data[features]


# =========================
# 8. SalePrice を予測
# =========================

test_predictions = final_model.predict(test_X)


# =========================
# 9. Kaggle提出用DataFrameを作る
# =========================

submission = pd.DataFrame({
    "Id": test_data["Id"],
    "SalePrice": test_predictions
})


# =========================
# 10. CSVとして保存
# =========================

submission.to_csv(
    "submission.csv",
    index=False
)


print("submission.csv を作成しました。")
print(submission.head())