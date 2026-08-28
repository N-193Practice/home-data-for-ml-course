import pandas as pd

home_data = pd.read_csv("data/train.csv")

print(home_data.describe())

print(home_data.shape)

print(home_data.columns)

print(home_data.dtypes)

avg_lot_size = round(home_data["LotArea"].mean())
newest_year = home_data["YearBuilt"].max()

print("平均土地面積:", avg_lot_size)
print("最も新しい建築年:", newest_year)