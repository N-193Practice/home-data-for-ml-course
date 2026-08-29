import pandas as pd

from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


# データ読み込み
home_data = pd.read_csv("data/train.csv")

# 目的変数
y = home_data["SalePrice"]

# 特徴量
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


# 学習用・検証用に分割
train_X, val_X, train_y, val_y = train_test_split(
    X,
    y,
    random_state=1
)


# max_leaf_nodesごとのMAEを計算する関数
def get_mae(max_leaf_nodes, train_X, val_X, train_y, val_y):

    model = DecisionTreeRegressor(
        max_leaf_nodes=max_leaf_nodes,
        random_state=1
    )

    model.fit(train_X, train_y)

    predictions = model.predict(val_X)

    mae = mean_absolute_error(
        val_y,
        predictions
    )

    return mae


# 試したい木のサイズ
candidate_max_leaf_nodes = [
    5,
    25,
    50,
    100,
    250,
    500
]


# それぞれのMAEを確認
for max_leaf_nodes in candidate_max_leaf_nodes:

    mae = get_mae(
        max_leaf_nodes,
        train_X,
        val_X,
        train_y,
        val_y
    )

    print(
        f"max_leaf_nodes: {max_leaf_nodes}, MAE: {mae}"
    )