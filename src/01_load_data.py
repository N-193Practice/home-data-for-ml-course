import pandas as pd

train_path = "data/train.csv"

home_data = pd.read_csv(train_path)

print(home_data.head())